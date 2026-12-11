#!/usr/bin/env python3
"""Screen measurable targets with participant-disjoint random forests."""
import argparse
import hashlib
import importlib.util
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn import __version__ as sklearn_version
from sklearn.metrics import (balanced_accuracy_score, roc_auc_score, f1_score,
                             mean_absolute_error, r2_score)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline


def load_discovery(path):
    spec = importlib.util.spec_from_file_location('discovery', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_model(binary, args, model_kind):
    if model_kind == 'random_forest':
        cls = RandomForestClassifier if binary else RandomForestRegressor
        options = dict(n_estimators=args.trees, min_samples_leaf=5,
                       max_features='sqrt', n_jobs=args.threads, random_state=args.seed)
        if binary:
            options['class_weight'] = 'balanced_subsample'
        return make_pipeline(SimpleImputer(strategy='median'), cls(**options))
    if binary:
        options = dict(solver='saga', C=args.C, l1_ratio=args.l1_ratio,
                       class_weight='balanced', max_iter=args.max_iter,
                       random_state=args.seed)
        # In scikit-learn 1.8+, l1_ratio selects the penalty directly.
        if tuple(map(int, sklearn_version.split('.')[:2])) < (1, 8):
            options['penalty'] = 'elasticnet'
        estimator = LogisticRegression(**options)
    else:
        estimator = ElasticNet(alpha=args.alpha, l1_ratio=args.l1_ratio,
                               max_iter=args.max_iter, random_state=args.seed)
    return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), estimator)


def main(model_kind='random_forest'):
    rf = model_kind == 'random_forest'
    prefix = 'rf' if rf else 'en'
    description = __doc__ if rf else 'Screen measurable targets with participant-disjoint elastic net models.'
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--root', type=Path, default=Path('data'))
    p.add_argument('--audit', type=Path, default=Path('results/association_discovery/full_variable_audit.csv'))
    p.add_argument('--discovery-script', dest='discovery_script', type=Path,
                   default=Path(__file__).resolve().with_name('association_discovery.py'))
    p.add_argument('--out', type=Path, default=Path('results') / model_kind)
    p.add_argument('--min-n', type=int, default=80)
    p.add_argument('--min-class', type=int, default=10)
    if rf:
        p.add_argument('--trees', type=int, default=200)
        p.add_argument('--threads', type=int, default=8)
    else:
        p.add_argument('--alpha', type=float, default=0.1, help='Regression regularization strength')
        p.add_argument('--C', type=float, default=1.0, help='Inverse classification regularization strength')
        p.add_argument('--l1-ratio', type=float, default=0.5)
        p.add_argument('--max-iter', type=int, default=5000)
    p.add_argument('--top', type=int, default=20)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--scope', choices=['all-measurable','symptom'], default='all-measurable')
    p.add_argument('--max-categories', type=int, default=12)
    p.add_argument('--min-prevalence', type=float, default=.01)
    a = p.parse_args()
    if a.min_n < 4 or a.min_class < 1 or a.top < 0:
        p.error('Invalid sample size or top predictor count')
    if rf and (a.trees < 1 or a.threads < 1):
        p.error('Trees and threads must be positive')
    if not rf and (a.alpha <= 0 or a.C <= 0 or not 0 < a.l1_ratio < 1 or a.max_iter < 1):
        p.error('Use positive alpha, C and max-iter, and 0 < l1-ratio < 1')
    a.out.mkdir(parents=True, exist_ok=True)
    discovery = load_discovery(a.discovery_script)
    audit = pd.read_csv(a.audit, dtype=str, keep_default_na=False)
    db = sqlite3.connect(a.out/f'{prefix}_checkpoint.sqlite')
    db.execute('CREATE TABLE IF NOT EXISTS results (file TEXT, target TEXT, payload TEXT, importance TEXT, PRIMARY KEY(file,target))')
    db.execute('CREATE TABLE IF NOT EXISTS config (signature TEXT)')
    sig = hashlib.sha256(a.audit.read_bytes()+a.discovery_script.read_bytes()+Path(__file__).read_bytes()+model_kind.encode()+json.dumps({k:str(v) for k,v in vars(a).items() if k not in ('threads','out')},sort_keys=True).encode()).hexdigest()
    old = db.execute('SELECT signature FROM config').fetchone()
    if old and old[0]!=sig:
        raise ValueError('Settings changed; use a new output directory.')
    if not old:
        db.execute('INSERT INTO config VALUES (?)',(sig,)); db.commit()

    def save(file, target, row, importance=()):
        db.execute('INSERT OR REPLACE INTO results VALUES (?,?,?,?)',(file,target,json.dumps(row),json.dumps(list(importance))))
        db.commit()

    for file, g in audit.groupby('file', sort=True):
        source, study = g.source.iloc[0], g.study_id.iloc[0]
        base = dict(file=file,source=source,study_id=study)
        selected = g[~g.analysis_role.isin(['excluded','administrative'])]
        identifier = next((x for x in discovery.IDS.get(source,()) if x in set(g.variable)),None)
        if identifier is None or selected.empty:
            save(file,'__file__',base|dict(status='no_trusted_id_or_features')); continue
        if not (a.root/file).is_file():
            save(file,'__file__',base|dict(status='missing_input')); continue
        done = {r[0] for r in db.execute('SELECT target FROM results WHERE file=?',(file,))}
        if '__complete__' in done: continue
        try:
            raw = pd.read_stata(a.root/file,columns=sorted(set(selected.variable)|{identifier}),convert_categoricals=False,convert_missing=False)
            ids = discovery.normalize_ids(raw[identifier]); mask = ids.notna()
            raw = raw.loc[mask].reset_index(drop=True); ids = ids.loc[mask].reset_index(drop=True)
            if ids.nunique()<a.min_n:
                save(file,'__file__',base|dict(status='too_few_people')); continue
            X, meta, _ = discovery.score_file(raw,selected,a)
            X[~np.isfinite(X)] = np.nan
            # Use a fixed participant split for every target in this file.
            train,test = next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=a.seed).split(X,groups=ids))
            print(f'{file}: {len(meta)} features, {ids.nunique()} people',flush=True)
            for j,m in enumerate(meta):
                target = m['feature']
                if target in done or (a.scope=='symptom' and m['role']!='putative_symptom'): continue
                row = base|dict(target=target,target_variable=m['variable'],target_label=m['label'],target_kind=m['kind'],target_role=m['role'])
                y = X[:,j]
                tr = train[np.isfinite(y[train])]; te = test[np.isfinite(y[test])]
                row.update(n_train_people=int(ids.iloc[tr].nunique()),n_test_people=int(ids.iloc[te].nunique()),n_train_rows=len(tr),n_test_rows=len(te))
                if row['n_train_people']<max(40,int(.6*a.min_n)) or row['n_test_people']<max(20,int(.2*a.min_n)):
                    save(file,target,row|dict(status='insufficient_people')); continue
                # Remove sibling encodings and matching question/concept labels.
                candidates = [k for k,b in enumerate(meta) if b['variable']!=m['variable'] and not (m['question_key'] and b['question_key']==m['question_key']) and not (m['concept'] and b['concept']==m['concept'])]
                keep = []
                for k in candidates:
                    z = X[tr,k]; z=z[np.isfinite(z)]
                    if len(z)>=max(20,int(.2*len(tr))) and np.unique(z).size>1: keep.append(k)
                if not keep or np.unique(y[tr]).size<2 or np.unique(y[te]).size<2:
                    save(file,target,row|dict(status='no_usable_predictors_or_constant_target')); continue
                # Binary targets use classification; ordered and numeric scales use regression.
                binary = m['kind'] in ('binary_explicit','binary_numeric','nominal_level') and np.unique(y[tr]).size==2
                if binary and not np.isin(y[te],np.unique(y[tr])).all():
                    save(file,target,row|dict(status='unseen_target_class')); continue
                yt,ye = y[tr],y[te]
                if binary:
                    levels = np.unique(yt); yt=(yt==levels[1]).astype(int); ye=(ye==levels[1]).astype(int)
                    if min(ids.iloc[tr[yt==c]].nunique() for c in (0,1))<a.min_class or min(ids.iloc[te[ye==c]].nunique() for c in (0,1))<3:
                        save(file,target,row|dict(status='rare_class')); continue
                    metric='balanced_accuracy'; row['positive_score']=float(levels[1])
                else:
                    metric='neg_mean_absolute_error'
                # Equal total weight per participant in the training set.
                counts=ids.iloc[tr].value_counts(); weights=1/ids.iloc[tr].map(counts).to_numpy(dtype=float); weights*=len(weights)/weights.sum()
                model=make_model(binary,a,model_kind)
                estimator=model.steps[-1][1]
                xt,xe=X[np.ix_(tr,keep)],X[np.ix_(te,keep)]
                model.fit(xt,yt,**{model.steps[-1][0]+'__sample_weight':weights})
                pred=model.predict(xe)
                w=1/ids.iloc[te].map(ids.iloc[te].value_counts()).to_numpy(dtype=float)
                row.update(status='ok',task='classification' if binary else 'regression',n_predictors=len(keep))
                if binary:
                    row.update(balanced_accuracy=float(balanced_accuracy_score(ye,pred,sample_weight=w)),auc=float(roc_auc_score(ye,model.predict_proba(xe)[:,1],sample_weight=w)),macro_f1=float(f1_score(ye,pred,average='macro',sample_weight=w)),baseline_balanced_accuracy=.5)
                else:
                    row.update(r2=float(r2_score(ye,pred,sample_weight=w)),mae=float(mean_absolute_error(ye,pred,sample_weight=w)),baseline_mae=float(mean_absolute_error(ye,np.full(len(ye),np.average(yt,weights=weights)),sample_weight=w)))
                # Rank training-set importance, then evaluate it on held-out people.
                importance_values = estimator.feature_importances_ if rf else np.asarray(estimator.coef_).ravel()
                if not rf:
                    row['nonzero_coefficients'] = int(np.count_nonzero(importance_values))
                    row['converged'] = bool(np.max(estimator.n_iter_) < a.max_iter)
                ranks=np.argsort(np.abs(importance_values))[::-1][:a.top]
                imp=[]
                from sklearn.metrics import get_scorer
                scorer=get_scorer(metric); baseline=scorer(model,xe,ye,sample_weight=w)
                rng=np.random.default_rng(a.seed)
                for k in ranks:
                    losses=[]
                    for _ in range(3):
                        perm=xe.copy(); perm[:,k]=rng.permutation(perm[:,k]); losses.append(baseline-scorer(model,perm,ye,sample_weight=w))
                    b=meta[keep[k]]
                    importance_field = 'impurity_importance' if rf else 'standardized_predictor_coefficient'
                    imp.append(base|dict(target=target,predictor=b['feature'],predictor_label=b['label'],permutation_mean=float(np.mean(losses)),permutation_metric=metric)|{importance_field:float(importance_values[k])})
                save(file,target,row,imp)
            db.execute('DELETE FROM results WHERE file=? AND target=?',(file,'__file__'))
            save(file,'__complete__',base|dict(status='file_complete'))
        except Exception as exc:
            save(file,'__file__',base|dict(status='error',error=f'{type(exc).__name__}: {exc}'))
            print(f'ERROR {file}: {exc}',flush=True)
    rows=[]; importance=[]
    for payload, imp in db.execute('SELECT payload,importance FROM results ORDER BY file,target'):
        rows.append(json.loads(payload)); importance.extend(json.loads(imp))
    performance = pd.DataFrame(rows)
    performance.to_csv(a.out/f'{prefix}_model_performance.csv.gz',index=False)
    imp_columns = ['file','source','study_id','target','predictor','predictor_label',
                   'impurity_importance' if rf else 'standardized_predictor_coefficient',
                   'permutation_mean','permutation_metric']
    pd.DataFrame(importance, columns=imp_columns).to_csv(a.out/f'{prefix}_predictor_importance.csv.gz',index=False)
    counts = performance['status'].value_counts().to_dict()
    summary = dict(model=model_kind, files=int(audit.file.nunique()), status_counts=counts,
                   settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()})
    (a.out/f'{prefix}_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    db.close()
    print(f'Results saved to {a.out}: {counts}',flush=True)
    if counts.get('error',0) or counts.get('missing_input',0):
        raise SystemExit(1)


if __name__=='__main__':
    main()
