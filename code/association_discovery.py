#!/usr/bin/env python3
"""Screen eligible measurements and calculate pairwise and longitudinal correlations."""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import re
import sqlite3
import sys
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as t_dist
from statsmodels.stats.multitest import multipletests

try:
    from threadpoolctl import threadpool_limits
except ImportError:
    from contextlib import nullcontext
    def threadpool_limits(limits=4):
        return nullcontext()

IDS = {'SWAN': ('SWANID',), 'MIDUS': ('M2ID', 'MRID', 'MIDUSID')}
MISSING = re.compile(r"don't know|dont know|do not know|does not know|\bn/?a\b|refus|missing|inapp|not applic|not asked|unknown|not available|no data|does not have|not interview|skipped|not ascertained|not reported|no response|not done|invalid|not collected|unable to answer", re.I)
SYMPTOMS = re.compile(r"pain|ache|sore|stiff|cramp|symptom|sweat|hot flash|flush|weak|fatigu|tired|sleep|insomnia|wake|woke|nervous|anxi|worr|irritab|angry|anger|depress|sad|blue|hopeless|fear|panic|lonel|stress|upset|mood|forget|memory|concentrat|cogniti|confus|dizz|vertigo|nause|vomit|diarrh|constipat|bloat|appetite|heartburn|reflux|chest|breath|cough|wheez|palpitat|urina|incontinen|leak|vaginal|dryness|itch|rash|bleed|spotting|period|menstru|headache|migraine|vision|hearing|numb|tingl|fever|chill|swollen|joint|muscle|back|neck|throat|irregular|restless|trouble|difficult|bothered|distress|health problem|unwell|sick|illness|lump", re.I)
ADMIN = re.compile(r"\b(id number|participant id|respondent id|swanid|family number|household number|interviewer|interview date|visit date|date of|birth date|start time|end time|time of day|minutes? since|hours? since|barcode|sample number|record number|batch|serial|plate|sequence|read depth|linking id|gender of|race of|zipcode|zip code|occupation|annual income|work for pay|job status|work status|school grade|address|prescription|medication|drug name|dosage|route of|multum|therapeutic class|icd9|icd10|reason for .* medication|other reason for .* hormones?|name of the)\b", re.I)
ORDINAL = re.compile(r"never|rarely|sometimes|often|always|almost every|several times|not at all|all the time|most of the time|some of the time|a little of the time|none of the time|mild|moderate|severe|very|extremely|much|little|frequency|daily|weekly|once a|every day|hardly ever|not bothered|a lot", re.I)
YES = re.compile(r"^(yes|true|present|experienced|have|had)$", re.I)
NO = re.compile(r"^(no|false|absent|not experienced|none)$", re.I)
COLUMNS = ['source','study_id','section','file','variable','variable_label','value_labels_json','symptom_review_candidate','possible_concepts','review_status']
PAIR_COLS = ['source','study_id','file','instrument','cohort_group','analysis','variable_a','variable_b','feature_a','feature_b','role_a','role_b','match_a','match_b','concept_a','concept_b','scale_a','scale_b','n_observations','r','p_value','mapping_status','q_fdr_within_file']


def truth(x):
    return str(x).strip().lower() in ('1','true','yes','y')


def slug(s):
    return re.sub(r'_+', '_', re.sub(r'[^a-z0-9]+', '_', str(s).lower())).strip('_')[:110]


def normalized_label(s):
    s = str(s).lower().strip()
    s = re.sub(r'\b(visit|wave)\s*\d+\b', ' ', s)
    s = re.sub(r'\b(past|last)\s+\d+\s+(days?|weeks?)\b', r'\2', s)
    s = re.sub(r'\s+', ' ', s)
    return slug(s)


def jdict(s):
    try:
        d = json.loads(s) if isinstance(s, str) else s
        return {float(k):str(v).strip() for k,v in d.items() if math.isfinite(float(k))} if isinstance(d,dict) else {}
    except (TypeError,ValueError,OverflowError):
        return {}


def jlist(s):
    try:
        arr=json.loads(s) if isinstance(s,str) else s
        v=sorted(set(float(x) for x in arr if math.isfinite(float(x))))
        return v if len(v)>=2 else []
    except (TypeError, ValueError, OverflowError):
        return []


def cohort_of(source, study, instrument):
    if source=='SWAN': return 'SWAN'
    if study in ('ICPSR_36532','ICPSR_37083','ICPSR_37095'): return 'MIDUS_REF'
    if study in ('ICPSR_02760','ICPSR_04652','ICPSR_36346','ICPSR_26841','ICPSR_38529','ICPSR_38837','ICPSR_25281','ICPSR_29282'): return 'MIDUS_ORIGINAL'
    return 'MIDUS_UNCLASSIFIED'


def instrument_of(study, is_repeated=False):
    if study in ('ICPSR_26841','ICPSR_37083','ICPSR_38529'): return 'diary'
    if is_repeated: return 'repeated_records'
    return 'survey_or_assessment'


def string(v):
    return '' if v is None or pd.isna(v) else str(v)


def prepare(args):
    inv=pd.read_csv(args.inventory, dtype=str,keep_default_na=False)
    required=set(COLUMNS)
    if not required.issubset(inv.columns):
        raise ValueError('Inventory missing: '+', '.join(sorted(required-set(inv.columns))))
    inv=inv.drop_duplicates(['file','variable'],keep='first').copy()
    old=pd.read_csv(args.triage,dtype=str,keep_default_na=False) if args.triage and args.triage.exists() else pd.DataFrame()
    old=old.drop_duplicates(['file','variable'],keep='first') if not old.empty else old
    if not old.empty:
        prior_cols=['file','variable']+[c for c in old.columns if c not in inv.columns and c not in ('source','study_id')]
        inv=inv.merge(old[prior_cols],on=['file','variable'],how='left',validate='one_to_one')
    for c in ['question_type','question_text','proposed_concept','recall_period','conditional','triage_priority','suggested_exclusion','proposed_valid_codes_json','proposed_reverse','proposed_scale_type','status','manual_concept','manual_valid_codes_json','manual_reverse','question_verified','codes_verified','direction_verified','eligibility_verified','question_group_key']:
        if c not in inv: inv[c]=''
    inv=inv.fillna('')
    def triage(r):
        label=r['variable_label']; v=r['variable']; low=label.lower()
        status=r['status'].strip().lower()
        has_symptom=bool(SYMPTOMS.search(label))
        flagged=truth(r['symptom_review_candidate'])
        old_candidate=bool(r['question_type'].strip() or r['proposed_concept'].strip() or flagged)
        auto_admin=bool(ADMIN.search(label)) or bool(re.fullmatch(r'(?:m2id|mrid|swanid|midusid|[abc]\d?famnum)',v,re.I))
        exclusion=str(r['suggested_exclusion']).strip()
        if status=='excluded': role='excluded'; reason='explicit_prior_exclusion'
        elif auto_admin: role='administrative';reason='administrative_pattern'
        elif exclusion: role='excluded';reason='prior_suggested_exclusion:'+exclusion
        elif has_symptom or old_candidate:
            role='putative_symptom';reason='symptom_language_or_existing_annotation'
        else:role='other_measurable';reason='no_symptom_evidence_not_an_automatic_exclusion'
        concept=r['manual_concept'].strip() or r['proposed_concept'].strip() or normalized_label(label)
        family=str(r['proposed_scale_type']).strip() or 'metadata_inferred_at_screen'
        recall=str(r['recall_period']).strip() or 'unspecified'
        # Exact question matching is separate from broad shared-concept matching.
        exact=normalized_label(r['question_text'] or label)
        broad=slug(concept)
        return pd.Series([role,reason,concept,exact,broad,family,recall,auto_admin or bool(status=='excluded')])
    inv[['analysis_role','triage_reason','discovery_concept','question_key','concept_key','proposed_family','proposed_recall','hard_exclude']]=inv.apply(triage,axis=1)
    args.out.mkdir(parents=True,exist_ok=True)
    inv.to_csv(args.out/'full_variable_audit.csv',index=False)
    if args.extra_reports:
        inv[inv.analysis_role=='putative_symptom'].to_csv(args.out/'all_putative_symptom_variables.csv',index=False)
    counts=inv.analysis_role.value_counts().to_dict()
    summary={'total_inventory_variables':len(inv),'number_of_files':int(inv.file.nunique()),'roles':counts,'all_inventory_rows_classified':True,
             'note':'No hard-coded shortlist. All nonadministrative measured variables are potentially screened; role is unverified metadata-based classification.'}
    (args.out/'prepare_summary.json').write_text(json.dumps(summary,indent=2))
    print('[prepare]',json.dumps(summary,indent=2))


def valid_codes_and_transform(r, col):
    labels=jdict(r.get('value_labels_json',''))
    manual=jlist(r.get('manual_valid_codes_json',''))
    proposal=jlist(r.get('proposed_valid_codes_json',''))
    # Manual codes override. Old proposal used only when it does not conflict with metadata.
    if manual: codes=manual; code_basis='manual_unverified_or_reviewed'
    elif proposal: codes=proposal; code_basis='prior_proposal_unverified'
    else:
        codes=sorted(k for k,v in labels.items() if not MISSING.search(v))
        code_basis='numeric_value_labels' if codes else 'unlabeled_numeric'
    # Pandas extension arrays may expose read-only NumPy buffers. Recoding must own the data.
    num=pd.to_numeric(col, errors='coerce').to_numpy(dtype='float64',na_value=np.nan).copy()
    # When value labels describe only nonresponse codes, there are no labelled
    # valid codes to restrict to. Mask the documented missing labels and retain
    # observed unlabelled numeric values for downstream QC instead.
    if labels and not codes:
        bad=[k for k,v in labels.items() if MISSING.search(v)]
        if bad: num[np.isin(num,bad)]=np.nan
        code_basis='missing_only_labels_numeric_other_values_unverified'
    if codes:
        allowed=np.array(codes)
        # Avoid naive "missing=9" rules: labels determine applicable codes.
        num[~np.isin(num,allowed)]=np.nan
    else:
        # Unlabeled questionnaire negatives usually represent nonresponse; preserve
        # signed continuous quantities only if variability suggests it is continuous.
        finite=num[np.isfinite(num)]
        nunq=len(np.unique(finite))
        if nunq<=30:
            num[num<0]=np.nan
        # Extreme sentinel values remain flagged for codebook review.
    known={k:v.lower().strip() for k,v in labels.items() if not MISSING.search(v)}
    binary_yes=set(k for k,v in known.items() if YES.fullmatch(v))
    binary_no=set(k for k,v in known.items() if NO.fullmatch(v))
    if binary_yes and binary_no and len(set(known))==2:
        mapped=np.full(len(num),np.nan)
        for x in binary_yes:mapped[num==x]=1.
        for x in binary_no:mapped[num==x]=0.
        num=mapped; kind='binary_explicit'; direction='yes=1'
    else:
        finite=np.unique(num[np.isfinite(num)])
        if finite.size<2:return [],dict(reason='too_few_levels',code_basis=code_basis,valid_n=int(np.isfinite(num).sum()))
        v_labels=[v for k,v in sorted(known.items())]
        looks_ordinal=any(ORDINAL.search(x) for x in v_labels) or truth(r.get('proposed_reverse','')) or str(r.get('proposed_scale_type','')).find('ordered')>=0
        reverse_flag=string(r.get('manual_reverse','')) or string(r.get('proposed_reverse',''))
        if reverse_flag in ('0','1'):
            reversed_score=reverse_flag=='1';direction='explicit_metadata_reverse='+reverse_flag
        elif known:
            lo=known.get(min(known), '').lower();hi=known.get(max(known),'').lower()
            high_burden=r'not at all|never|none of the time|no symptom|not bothered|no|absent'
            reversed_score=bool(re.search(high_burden,hi) and not re.search(high_burden,lo))
            direction='label_endpoint_inference_unverified'
        else: reversed_score=False;direction='unknown_direction'
        if looks_ordinal and reversed_score:
            num[np.isfinite(num)] = float(np.nanmax(num)+np.nanmin(num))-num[np.isfinite(num)]
        if len(known)>2 and not looks_ordinal:
            kind='nominal'
        elif finite.size==2:kind='binary_numeric'
        elif looks_ordinal:kind='ordinal'
        elif finite.size>=15:kind='continuous_or_count'
        else:kind='ordinal_unverified'
    val=np.isfinite(num)
    n=int(val.sum());unique=int(np.unique(num[val]).size)
    base_info=dict(reason='eligible',kind=kind,code_basis=code_basis,direction=direction,valid_n=n,levels=unique,
        suspected_unlabelled_sentinel=bool(not codes and np.any(np.isin(num[val],[77,88,99,777,888,999,9999]))))
    if unique<2:return [],base_info|{'reason':'constant'}
    if kind=='nominal':
        levels=sorted(set(num[val]))
        if len(levels)>r['_max_categories']:
            return [],base_info|{'reason':'nominal_too_many_levels'}
        features=[]
        for lev in levels:
            f=np.full(num.size,np.nan)
            f[val]=(num[val]==lev).astype(float)
            prevalence=float(np.nanmean(f))
            if min(prevalence,1-prevalence)<r['_min_prevalence']: continue
            features.append((f,'nominal_level',str(lev)))
        return features,base_info
    return [(num,kind,'')],base_info


def score_file(raw, selected, args):
    """Score EVERY selected variable, not an arbitrary 22/34/36 variable list."""
    cols=[];meta=[];audit=[]
    for r in selected.to_dict('records'):
        name=r['variable']
        if name not in raw.columns:
            audit.append({'file':r['file'],'variable':name,'reason':'not_in_physical_file'})
            continue
        r['_max_categories']=args.max_categories
        r['_min_prevalence']=args.min_prevalence
        feats,info=valid_codes_and_transform(r,raw[name])
        for status_idx,(vec,kind,level) in enumerate(feats):
            # screen validity at column level; per-pair minimum checked in matrix stage.
            finite=np.isfinite(vec)
            if int(finite.sum())<args.min_n or len(np.unique(vec[finite]))<2:continue
            base=r['variable']; feat=f'{base}__cat_{slug(level)}' if level else base
            concept=r['discovery_concept']
            qkey=r['question_key']
            # Key is metadata proposal, not a clinical harmonization approval.
            # Exact question and scoring family are retained to avoid false cross matching.
            match=f'{r["concept_key"]}::{r["proposed_recall"]}::{kind}'
            if level: match += f'::level_{slug(level)}'
            cols.append(vec.astype('float64',copy=False))
            meta.append(dict(variable=base,feature=feat,role=r['analysis_role'],concept=concept,question_key=qkey,
                match=match,kind=kind,level=level,mapping_status=r.get('status','unreviewed') or 'unreviewed',
                direction=info['direction'],code_basis=info['code_basis'],label=r['variable_label'],recall=r['proposed_recall']))
        audit.append(dict(file=r['file'],variable=name,reason=info['reason'],role=r['analysis_role'],
              kind=info.get('kind',''),code_basis=info.get('code_basis',''),direction=info.get('direction',''),
              valid_n=info.get('valid_n',0),levels=info.get('levels',''),n_features=len(feats),
              suspected_unlabelled_sentinel=info.get('suspected_unlabelled_sentinel',False)))
    X=np.column_stack(cols) if cols else np.empty((len(raw),0),dtype='float64')
    return X,meta,audit


class StreamedPairWriter:
    def __init__(self, path):
        self.path=path;self.temp=path.with_suffix('.temporary.csv')
        self.temp.parent.mkdir(parents=True,exist_ok=True)
        if self.temp.exists():self.temp.unlink()
        self.pvals=[];self.total=0
    def add(self, df):
        if df.empty:return
        df.to_csv(self.temp,mode='a',index=False,header=not self.temp.exists(),columns=PAIR_COLS[:-1])
        self.pvals.append(df['p_value'].to_numpy('float64'))
        self.total+=len(df)
    def finish(self):
        if not self.total:
            pd.DataFrame(columns=PAIR_COLS).to_csv(self.path,compression='gzip',index=False)
            return 0
        p=np.concatenate(self.pvals)
        q=np.full(len(p),np.nan)
        finite=np.isfinite(p)
        if finite.any():q[finite]=multipletests(p[finite],method='fdr_bh')[1]
        start=0;first=True
        with gzip.open(self.path,'wt',newline='') as dest:
            for df in pd.read_csv(self.temp,chunksize=100_000,low_memory=False):
                end=start+len(df)
                df['q_fdr_within_file']=q[start:end]
                df.to_csv(dest,index=False,header=first,columns=PAIR_COLS)
                first=False;start=end
        self.temp.unlink()
        return self.total


def calculate_all_pairs(X,meta,context,writer,args,within=False):
    n,p=X.shape
    if p<2:return 0
    # Non-missing pairwise complete-case Pearson, including true negative signs.
    # It is *not* a pairwise Spearman approximation.
    M=np.isfinite(X).astype('float64')
    V=np.nan_to_num(X,nan=0.)
    V2=V*V
    b=args.block
    generated=0
    with threadpool_limits(limits=args.threads):
        for i in range(0,p,b):
            ii=slice(i,min(p,i+b));Xi=V[:,ii];Mi=M[:,ii];Qxi=V2[:,ii]
            for j in range(i,p,b):
                jj=slice(j,min(p,j+b));Xj=V[:,jj];Mj=M[:,jj];Qxj=V2[:,jj]
                nobs=Mi.T@Mj
                cross=Xi.T@Xj
                si=Xi.T@Mj
                sj=Mi.T@Xj
                qi=Qxi.T@Mj
                qj=Mi.T@Qxj
                with np.errstate(divide='ignore',invalid='ignore'):
                    cov=cross-si*sj/nobs
                    vi=qi-si**2/nobs
                    vj=qj-sj**2/nobs
                    rho=cov/np.sqrt(np.maximum(vi,0)*np.maximum(vj,0))
                rho=np.clip(rho,-1,1)
                keep=(nobs>=args.min_n)&np.isfinite(rho)&(vi>1e-10)&(vj>1e-10)
                if i==j:keep &=np.triu(np.ones(keep.shape,dtype=bool),k=1)
                rr,cc=np.where(keep)
                if not len(rr):continue
                ais=rr+i;bjs=cc+j
                # Do not correlate one categorical item against its own one-hot levels.
                distinct=np.array([meta[a]['variable']!=meta[c]['variable'] for a,c in zip(ais,bjs)],bool)
                ais=ais[distinct];bjs=bjs[distinct]
                if not len(ais):continue
                r=rho[rr[distinct],cc[distinct]]
                ns=nobs[rr[distinct],cc[distinct]].astype(int)
                if within:
                    pv=np.full(len(r),np.nan)
                else:
                    with np.errstate(divide='ignore',invalid='ignore'):
                        tstat=r*np.sqrt(np.maximum(ns-2,0)/(1-r*r))
                    pv=2*t_dist.sf(np.abs(tstat),df=np.maximum(ns-2,1))
                    pv=np.nan_to_num(pv,nan=1.0)
                rows=[]
                for aa,bb,rv,pvalue,nn in zip(ais,bjs,r,pv,ns):
                    a=meta[aa];bbm=meta[bb]
                    rows.append((context['source'],context['study_id'],context['file'],context['instrument'],
                                 context['cohort_group'],context['analysis'],a['variable'],bbm['variable'],
                                 a['feature'],bbm['feature'],a['role'],bbm['role'],a['match'],bbm['match'],
                                 a['concept'],bbm['concept'],a['kind'],bbm['kind'],int(nn),float(rv),
                                 float(pvalue) if np.isfinite(pvalue) else np.nan,
                                 'EXPLORATORY_UNVERIFIED'))
                writer.add(pd.DataFrame.from_records(rows,columns=PAIR_COLS[:-1]))
                generated+=len(rows)
    return generated


def normalize_ids(s):
    a=s.astype('string').str.strip().str.replace(r'\.0+$','',regex=True)
    return a.mask(a.isin(['','nan','None','<NA>','NaN']))


def screen(args):
    tab=pd.read_csv(args.out/'full_variable_audit.csv',dtype=str,keep_default_na=False)
    args.out.joinpath('pairs').mkdir(parents=True,exist_ok=True)
    cover=[]; audits=[];errors=[];feature_audit=[]
    preserved=set()
    if args.resume:
        # Resume the *same* screening settings and full-variable audit. The
        # pre-v7.2 summary did not record every CLI knob, so the caller must
        # keep the same min-n, scope, maximum categories, prevalence and inputs.
        path_coverage=args.out/'file_coverage.csv'
        if not path_coverage.exists():
            raise FileNotFoundError('Cannot --resume without existing file_coverage.csv; use a fresh --out directory.')
        prev=pd.read_csv(path_coverage,dtype=str,keep_default_na=False)
        if 'file' not in prev or 'reason' not in prev:
            raise ValueError('Existing coverage lacks file/reason; cannot safely resume')
        if prev.file.duplicated().any():
            raise ValueError('Duplicate file records in prior file_coverage.csv; cannot safely resume')
        if not set(prev.file).issubset(set(tab.file)):
            raise ValueError('Full-variable audit has changed relative to prior coverage; use a new output directory')
        summary_path=args.out/'screen_summary.json'
        if summary_path.exists():
            previous=json.loads(summary_path.read_text())
            if previous.get('scope')!=args.scope or int(previous.get('files_in_inventory',-1))!=tab.file.nunique() or int(previous.get('full_inventory_rows',-1))!=len(tab):
                raise ValueError('Screen scope or inventory changed; cannot safely resume this output directory')
        for row in prev.to_dict('records'):
            rel=row['file']; reason=row.get('reason','')
            if reason=='analyzed':
                pairpath=args.out/row.get('pair_file','')
                withinpath=Path(str(pairpath).replace('_between.csv.gz','_within_daily.csv.gz'))
                repeated=truth(row.get('repeated_records',''))
                if not pairpath.is_file() or pairpath.stat().st_size==0 or (repeated and (not withinpath.is_file() or withinpath.stat().st_size==0)):
                    continue  # The file is incomplete: rescreen it.
            elif reason.startswith('error') or not reason:
                continue
            for key in ('n_pairs_between','n_pairs_within'):
                row[key]=int(float(row.get(key) or 0))
            cover.append(row)
            preserved.add(rel)
        for name,target in (('field_scoring_audit.csv',audits),('feature_eligibility_audit.csv',feature_audit)):
            pth=args.out/name
            if pth.exists():
                previous_audit=pd.read_csv(pth,dtype=str,keep_default_na=False)
                if 'file' in previous_audit:
                    target.extend(previous_audit.loc[previous_audit.file.isin(preserved)].to_dict('records'))
        print(f'[resume] Keeping {len(preserved)} previously completed/skipped files; only unfinished files will be screened.',flush=True)
    else:
        # A normal new run starts fresh. Never use it in an existing directory
        # if you want to keep results; use --resume instead.
        for stale in (args.out/'pairs').glob('*_between.csv.gz'): stale.unlink()
        for stale in (args.out/'pairs').glob('*_within_daily.csv.gz'): stale.unlink()
    for num,(relative,g) in enumerate(tab.groupby('file',sort=True),start=1):
        if relative in preserved:
            continue
        source=g.source.iloc[0];study=g.study_id.iloc[0]
        prefix=f'{num:02d}_{slug(study)}_{slug(Path(relative).stem)}'
        # Clear orphaned outputs for this *failed* file only. Its successful
        # siblings, pair files and audits are preserved.
        for old_pair in (args.out/'pairs').glob(prefix+'_*'):
            if old_pair.is_file() and (old_pair.name.endswith('.csv.gz') or old_pair.name.endswith('.temporary.csv')):
                old_pair.unlink()
        selected=g.loc[~g.analysis_role.isin(['excluded','administrative'])].copy()
        if args.scope=='symptom': selected=selected[selected.analysis_role=='putative_symptom']
        if selected.empty:
            cover.append(dict(file=relative,reason='no_candidate_fields',n_screened=0));continue
        path=args.root/relative
        if not path.exists():
            errors.append(dict(file=relative,error='file_missing',traceback=''))
            cover.append(dict(file=relative,source=source,study_id=study,reason='error_file_missing'))
            continue
        identifier=next((idname for idname in IDS.get(source,()) if idname in set(g.variable)),None)
        if identifier is None:
            cover.append(dict(file=relative,reason='no_trusted_person_id;not_screened',n_screened=0))
            continue
        try:
            to_read=[identifier]+[s for s in selected.variable if s!=identifier]
            raw=pd.read_stata(path,columns=sorted(set(to_read)),convert_categoricals=False,convert_missing=False)
            ids=normalize_ids(raw[identifier])
            mask=ids.notna()
            raw=raw.loc[mask].reset_index(drop=True)
            ids=ids.loc[mask].reset_index(drop=True)
            if raw.empty:cover.append(dict(file=relative,reason='no_id_rows',n_screened=0));continue
            X,meta,details=score_file(raw,selected,args)
            audits.extend(details)
            # Only unambiguous one-to-one item mappings can enter cross-file comparison.
            # All features still enter discovery, regardless of ambiguous match keys.
            freq=Counter(m['match'] for m in meta)
            for m in meta:
                m['crossmatch_status']='one_to_one_provisional' if freq[m['match']]==1 else 'ambiguous_same_concept_within_file'
                if freq[m['match']]>1:m['match']=''
                feature_audit.append({**m,'file':relative,'source':source,'study_id':study})
            if not len(meta):
                cover.append(dict(file=relative,reason='no_valid_features',n_screened=len(selected),n_people=ids.nunique()))
                continue
            is_repeated=bool(ids.duplicated().any())
            instrument=instrument_of(study,is_repeated)
            cohort=cohort_of(source,study,instrument)
            local_p=args.out/'pairs'/f'{prefix}_between.csv.gz'
            if is_repeated:
                df=pd.DataFrame(X,columns=range(len(meta)))
                df['_id']=ids.to_numpy()
                Xm=df.groupby('_id',sort=False).mean(numeric_only=True).to_numpy(dtype=float)
            else:Xm=X
            ctx=dict(source=source,study_id=study,file=relative,instrument=instrument,cohort_group=cohort,analysis='between_person')
            out=StreamedPairWriter(local_p)
            n_between=calculate_all_pairs(Xm,meta,ctx,out,args,within=False)
            out.finish()
            n_within=0
            if is_repeated:
                # Demean by participant; N is record pairs, *not* independent sample size.
                # No naive p-values for same-person clustered observations.
                df=pd.DataFrame(X,columns=range(len(meta)))
                df['_id']=ids.to_numpy()
                counts=df['_id'].map(df['_id'].value_counts())
                eligible=counts>=2
                means=df.groupby('_id',sort=False).transform('mean')
                centered=df.drop(columns=['_id']).sub(means).to_numpy(dtype=float, copy=True)
                centered[~eligible.to_numpy(),:]=np.nan
                local_w=args.out/'pairs'/f'{prefix}_within_daily.csv.gz'
                ctx2=ctx|dict(analysis='within_person_centered_descriptive')
                write2=StreamedPairWriter(local_w)
                n_within=calculate_all_pairs(centered,meta,ctx2,write2,args,within=True)
                write2.finish()
            for m in meta:
                m.update(file=relative,source=source,study_id=study,instrument=instrument,cohort_group=cohort)
            cover.append(dict(file=relative,source=source,study_id=study,reason='analyzed',raw_rows=len(X),n_people=int(ids.nunique()),
                   repeated_records=is_repeated,n_fields_selected=len(selected),n_derived_features=len(meta),
                   n_putative_symptom_features=sum(x['role']=='putative_symptom' for x in meta),
                   n_pairs_between=n_between,n_pairs_within=n_within,
                   pair_file=str(local_p.relative_to(args.out))))
            print(f'[screen {num}/{tab.file.nunique()}] {Path(relative).name} | {len(meta)} features | {n_between:,} between, {n_within:,} within',flush=True)
        except Exception as exc:
            for broken in (args.out/'pairs').glob(prefix+'_*'):
                if broken.is_file() and (broken.name.endswith('.csv.gz') or broken.name.endswith('.temporary.csv')):
                    broken.unlink()
            errors.append(dict(file=relative,error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc(limit=8)))
            cover.append(dict(file=relative,source=source,study_id=study,reason='error'))
            print(f'[ERROR] {relative}: {exc}',file=sys.stderr,flush=True)
    pd.DataFrame(cover).to_csv(args.out/'file_coverage.csv',index=False)
    pd.DataFrame(audits).to_csv(args.out/'field_scoring_audit.csv',index=False)
    pd.DataFrame(feature_audit).to_csv(args.out/'feature_eligibility_audit.csv',index=False)
    pd.DataFrame(errors,columns=['file','error','traceback']).to_csv(args.out/'screen_errors.csv',index=False)
    (args.out/'screen_summary.json').write_text(json.dumps(dict(files_in_inventory=int(tab.file.nunique()),analyzed=int(sum(x.get('reason')=='analyzed' for x in cover)),
        total_between_pairs=int(sum(x.get('n_pairs_between',0) for x in cover)),total_within_pairs=int(sum(x.get('n_pairs_within',0) for x in cover)),
        errors=len(errors),files_with_a_coverage_record=len(cover),full_inventory_rows=len(tab),scope=args.scope,
        limitations=['Every nonadministrative numeric field was evaluated for eligibility in all-measurable mode.',
          'Pearson correlations calculated on coded numeric responses; not automatically validated clinical symptom scores.',
          'Within-person diary correlations are descriptive (no independence-based p-values).',
          'Study panel samples may overlap; physical file is not an independent cohort.',
          'Within-file FDR covers all tested between-person pairs in that physical file.',
          'All participant records remain local; only aggregates written.']),indent=2))
    if errors and not args.allow_partial:
        raise RuntimeError(f'Screening failed for {len(errors)} files; see screen_errors.csv in {args.out}. Cross-cohort comparison NOT run. To allow partial output use --allow-partial.')



def swan_longitudinal(args):
    """All eligible repeated SWAN stems, consecutive-visit within-person changes.

    A stem is linked ONLY when it occurs in >=2 visits with compatible valid
    numeric code sets and feature type. This is not manually verified harmonization.
    No participant rows, IDs, or person-level deltas are exported.
    """
    tab=pd.read_csv(args.out/'full_variable_audit.csv',dtype=str,keep_default_na=False)
    tab=tab[tab.source=='SWAN'].copy()
    frame_list=[];feature_records=[];review=[]
    for rel,g in tab.groupby('file',sort=True):
        base=g[g.analysis_role=='putative_symptom']
        # Infer visit from recurring wave-number suffixes (not ICPSR project numbers).
        wave_guesses=[]
        for v in base.variable:
            mt=re.fullmatch(r'(.+?)(10|[0-9])',v)
            if mt:wave_guesses.append(int(mt.group(2)))
        if not wave_guesses:continue
        count=Counter(wave_guesses)
        wave,n_guess=count.most_common(1)[0]
        if n_guess<args.min_wave_stems:
            review.append(dict(file=rel,reason='not_a_recognized_swan_visit',wave=wave,n_guesses=n_guess))
            continue
        chosen=[]
        for r in g.to_dict('records'):
            if r['analysis_role'] in ('excluded','administrative'):continue
            mt=re.fullmatch(r'(.+?)(10|[0-9])',r['variable'])
            if not mt or int(mt.group(2))!=wave:continue
            r['_long_stem']=mt.group(1)
            chosen.append(r)
        if not chosen:continue
        path=args.root/rel
        if not path.exists():
            review.append(dict(file=rel,reason='file_missing',wave=wave));continue
        try:
            raw=pd.read_stata(path,columns=['SWANID']+[r['variable'] for r in chosen],
                            convert_categoricals=False,convert_missing=False)
            pid=normalize_ids(raw['SWANID'])
            good=pid.notna()
            raw=raw.loc[good].reset_index(drop=True)
            pid=pid.loc[good].reset_index(drop=True)
            X,meta,audits=score_file(raw,pd.DataFrame(chosen),args)
            if not meta:continue
            var_r={r['variable']:r for r in chosen}
            fields={};existing=set()
            for i,m in enumerate(meta):
                orig=var_r[m['variable']]
                stem=orig['_long_stem']
                lev=slug(m['level']) if m['level'] else ''
                identity=f'{stem}__cat_{lev}' if lev else stem
                # A conservative numeric response signature. Code sets must
                # agree even if wave-specific prose labels use different case.
                manual=jlist(orig.get('manual_valid_codes_json',''))
                prior=jlist(orig.get('proposed_valid_codes_json',''))
                labelcodes=sorted(k for k,v in jdict(orig.get('value_labels_json','')).items() if not MISSING.search(v))
                nums=manual or prior or labelcodes
                signature=json.dumps(nums)
                if identity in existing:
                    review.append(dict(file=rel,reason='ambiguous_stem_within_wave',stem=identity,wave=wave));continue
                existing.add(identity)
                fields[identity]=X[:,i]
                feature_records.append(dict(stem=identity,wave=wave,source_variable=m['variable'],
                         study_id=orig['study_id'],file=rel,scale=m['kind'],
                         signature=signature,role=m['role'],label=m['label'],
                         direction=m['direction'],code_basis=m['code_basis']))
            f=pd.DataFrame(fields)
            f['_id']=pid.to_numpy();f['_wave']=wave
            if f['_id'].duplicated().any():
                f=f.groupby(['_id','_wave'],as_index=False).mean(numeric_only=True)
                review.append(dict(file=rel,reason='duplicate_ids_collapsed_within_wave',wave=wave))
            frame_list.append(f)
            print(f'[SWAN longitudinal] visit {wave}: {len(fields)} features, {len(f)} people',flush=True)
        except Exception as exc:
            review.append(dict(file=rel,reason=f'{type(exc).__name__}: {exc}',wave=wave))
    audit=pd.DataFrame(feature_records)
    if not len(audit):
        pd.DataFrame(review).to_csv(args.out/'swan_longitudinal_review.csv',index=False)
        print('[SWAN longitudinal] no compatible files found',flush=True)
        return
    eligible=[]
    for stem,g in audit.groupby('stem'):
        why='eligible'
        if g.wave.nunique()<2:why='only_one_visit'
        elif g.signature.nunique()>1:why='incompatible_valid_codes_between_waves'
        elif g.scale.nunique()>1:why='incompatible_feature_type'
        elif len(g)!=g.wave.nunique():why='duplicate_stem_mapping'
        if why=='eligible':eligible.append(stem)
        audit.loc[g.index,'longitudinal_status']=why
    audit.to_csv(args.out/'swan_longitudinal_stem_audit.csv',index=False)
    pd.DataFrame(review,columns=['file','reason','wave','stem','n_guesses']).to_csv(args.out/'swan_longitudinal_review.csv',index=False)
    # Retain all eligible stems; no predefined symptom list or top-k selection.
    if not eligible:
        print('[SWAN longitudinal] zero eligible repeated features after code-compatibility check',flush=True)
        return
    combined=pd.concat([f[['_id','_wave']+[x for x in eligible if x in f.columns]]
                        for f in frame_list],ignore_index=True,sort=False)
    combined=combined.sort_values(['_id','_wave'],kind='stable').reset_index(drop=True)
    transitions=combined.groupby('_id',sort=False)['_wave'].diff().eq(1).to_numpy()
    diffs=combined.groupby('_id',sort=False)[eligible].diff().to_numpy(dtype=float, copy=True)
    diffs[~transitions,:]=np.nan
    usable=np.sum(np.isfinite(diffs),axis=0)>=args.min_n
    elig=[x for x,b in zip(eligible,usable) if b]
    diffs=diffs[:,usable]
    meta=[]
    for stem in elig:
        rec=audit[audit.stem==stem].iloc[0]
        meta.append(dict(variable=stem,feature=stem,role=rec.role,concept=stem,match=stem,
                         kind=rec.scale,level='',mapping_status='unverified_cross_wave_stem'))
    args.out.joinpath('pairs').mkdir(parents=True,exist_ok=True)
    dest=args.out/'pairs'/'SWAN_all_consecutive_visit_changes.csv.gz'
    writer=StreamedPairWriter(dest)
    ctx=dict(source='SWAN',study_id='SWAN_CONSECUTIVE_VISITS',file='ALL_SWAN_VISITS',
             instrument='longitudinal_consecutive_visits',cohort_group='SWAN',
             analysis='within_person_change_descriptive')
    total=calculate_all_pairs(diffs,meta,ctx,writer,args,within=True)
    writer.finish()
    summary=dict(visits_included=sorted(int(x) for x in audit.wave.unique()),
                repeated_stems_checked=int(audit.stem.nunique()),
                eligible_repeated_stems=int(len(eligible)),
                eligible_stems_with_enough_transitions=int(len(elig)),
                total_person_visit_rows=int(len(combined)),
                total_consecutive_transitions=int(transitions.sum()),
                pairwise_change_correlations=int(total),
                caution='Repeated changes for one person are dependent: descriptive r only, no naive p-values. Equal visit numbers do not imply equal calendar intervals. Stem and code compatibility remain unverified.')
    (args.out/'swan_longitudinal_summary.json').write_text(json.dumps(summary,indent=2))
    print('[SWAN longitudinal]',json.dumps(summary,indent=2))


def compare(args):
    summary_file=args.out/'screen_summary.json'
    if summary_file.exists():
        summary=json.loads(summary_file.read_text())
        if summary.get('errors',0) and not args.allow_partial:
            raise RuntimeError('Comparison blocked: screening has failed files; fix and rerun --stage screen --resume first.')
    coverage_file=args.out/'file_coverage.csv'
    if coverage_file.exists():
        coverage=pd.read_csv(coverage_file,dtype=str,keep_default_na=False)
        if len(coverage)!=coverage.file.nunique():
            raise RuntimeError('Comparison blocked: duplicate coverage records')
        # Orphans from old runs must not silently enter cross-cohort comparisons.
        expected={str(args.out/row['pair_file']) for row in coverage.to_dict('records')
                  if row.get('reason')=='analyzed' and row.get('pair_file')}
        existing={str(p) for p in (args.out/'pairs').glob('*_between.csv.gz')}
        if not expected.issubset(existing):
            raise RuntimeError('Comparison blocked: missing pair files for analyzed datasets')
        for stray in existing-expected:
            Path(stray).unlink()
    files=sorted((args.out/'pairs').glob('*_between.csv.gz'))
    if not files:raise FileNotFoundError('No between-person pair files. Run --stage screen first.')
    db=args.out/'comparison_work.sqlite'
    if db.exists():db.unlink()
    con=sqlite3.connect(str(db))
    con.execute('PRAGMA journal_mode=OFF')
    con.execute('PRAGMA synchronous=OFF')
    con.execute('CREATE TABLE pairs (pair_key TEXT, cohort TEXT, instrument TEXT, file TEXT, rho REAL, n INTEGER, q REAL, role TEXT, a TEXT, b TEXT)')
    added=0
    for path in files:
        for z in pd.read_csv(path, chunksize=100_000,low_memory=False):
            if z.empty:continue
            z=z.loc[(z['match_a'].notna())&(z['match_b'].notna())]
            if z.empty:continue
            # Cross-source comparisons are candidate mappings, NEVER approved by name alone.
            a=z.match_a.astype(str);b=z.match_b.astype(str)
            z=z.loc[(a!=b)].copy()
            if z.empty:continue
            a=z.match_a.astype(str);b=z.match_b.astype(str)
            z['key']=np.where(a<b,a+'___'+b,b+'___'+a)
            z['role_pair']=np.where((z.role_a=='putative_symptom') & (z.role_b=='putative_symptom'),
                                    'putative_symptom_pair','other_exploratory_pair')
            data=list(zip(z['key'],z.cohort_group,z.instrument,z.file,z.r,z.n_observations,
                          z.q_fdr_within_file,z.role_pair,z.concept_a,z.concept_b))
            con.executemany('INSERT INTO pairs VALUES (?,?,?,?,?,?,?,?,?,?)',data)
            added+=len(data)
        print('[compare]',path.name,flush=True)
    con.commit()
    con.execute('CREATE INDEX ix_comp ON pairs(pair_key,instrument,cohort)')
    # Collapse repeated panels inside cohort family BEFORE cross-cohort matching.
    rows=pd.read_sql_query('SELECT pair_key,cohort,instrument,COUNT(*) AS n_contexts,AVG(rho) AS mean_r,MIN(rho) AS min_r,MAX(rho) AS max_r,MAX(role) AS role,MAX(a) AS example_a,MAX(b) AS example_b FROM pairs GROUP BY pair_key,cohort,instrument',con)
    con.close()
    # Convert to summary in one row per matched pair, making independence explicit.
    grouped=[]
    if len(rows):
        for (key,instrument),grp in rows.groupby(['pair_key','instrument'],sort=False):
            if grp.cohort.nunique()<2:continue
            g=grp.set_index('cohort')
            effects=g.mean_r.to_numpy(float)
            grouped.append(dict(pair_key=key,instrument=instrument,cohort_groups=';'.join(sorted(g.index)),
                n_cohort_groups=len(g),n_total_file_contexts=int(g.n_contexts.sum()),
                min_r=float(np.min(effects)),max_r=float(np.max(effects)),
                effect_range=float(np.max(effects)-np.min(effects)),
                same_direction=bool(np.all(effects>0) or np.all(effects<0)),
                median_r=float(np.median(effects)),
                swan_r=float(g.loc['SWAN','mean_r']) if 'SWAN' in g.index else np.nan,
                midus_original_r=float(g.loc['MIDUS_ORIGINAL','mean_r']) if 'MIDUS_ORIGINAL' in g.index else np.nan,
                midus_refresher_r=float(g.loc['MIDUS_REF','mean_r']) if 'MIDUS_REF' in g.index else np.nan,
                original_vs_refresher_independent=bool('MIDUS_ORIGINAL' in g.index and 'MIDUS_REF' in g.index),
                role_pair='putative_symptom_pair' if (g.role=='putative_symptom_pair').all() else 'mixed_or_other',
                comparison_status='UNVERIFIED_CONCEPT_AND_SCALE_MATCH'))
    out=pd.DataFrame(grouped)
    if out.empty:
        out=pd.DataFrame(columns=['pair_key','instrument','n_cohort_groups','same_direction','original_vs_refresher_independent','comparison_status'])
    else:
        out=out.sort_values(['original_vs_refresher_independent','n_cohort_groups','effect_range'],ascending=[False,False,True])
    out.to_csv(args.out/'all_cross_cohort_matching_candidates.csv',index=False)
    if 'role_pair' in out.columns:
        out[out.role_pair.eq('putative_symptom_pair')].to_csv(args.out/'putative_symptom_cross_cohort_candidates.csv',index=False)
    else:
        out.to_csv(args.out/'putative_symptom_cross_cohort_candidates.csv',index=False)
    # Keep comparisons, including same-cohort repeats, for manual study review.
    rows.to_csv(args.out/'all_contexts_cohort_summaries.csv',index=False)
    summary={'all_pair_rows_considered':added,'cross_cohort_candidate_pairs':len(out),
             'putative_symptom_candidate_pairs':int((out.get('role_pair',pd.Series(dtype=str))=='putative_symptom_pair').sum()),
             'independent_original_vs_refresher_candidates':int(out.get('original_vs_refresher_independent',pd.Series(dtype=bool)).fillna(False).sum()),
             'warning':'Shared concept names are UNVERIFIED candidate harmonizations, not scientific replication; cohort-level means across repeated panels are descriptive; recall and eligibility must be checked.'}
    (args.out/'compare_summary.json').write_text(json.dumps(summary,indent=2))
    print('[compare]',json.dumps(summary,indent=2))
    if not args.keep_db:db.unlink(missing_ok=True)


def cli():
    p=argparse.ArgumentParser(description='Full-inventory SWAN/MIDUS discovery; participant-level data never exported.')
    p.add_argument("--extra-reports", action="store_true", help="Write additional review tables.")
    p.add_argument('--stage',choices=['prepare','screen','swan-longitudinal','compare','all'],default='all')
    p.add_argument('--root',type=Path,default=Path('data'))
    p.add_argument('--inventory',type=Path,default=Path('results/cross_dataset_inventory/all_variables.csv'))
    p.add_argument('--triage',type=Path,default=Path('results/symptom_discovery_v5/all_candidate_triage.csv'))
    p.add_argument('--out',type=Path,default=Path('results/association_discovery'))
    p.add_argument('--scope',choices=['all-measurable','symptom'],default='all-measurable',help='Default is all nonadministrative numeric fields, no symptom shortlist.')
    p.add_argument('--min-n',type=int,default=80)
    p.add_argument('--block',type=int,default=80)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--max-categories',type=int,default=12)
    p.add_argument('--min-prevalence',type=float,default=.01)
    p.add_argument('--min-wave-stems',type=int,default=20,help='Minimum number of symptom-like wave suffixes to recognize a SWAN visit; avoids ancillary projects.')
    p.add_argument('--keep-db',action='store_true')
    p.add_argument('--resume',action='store_true',help='Reuse completed files in this output directory; recompute failed or missing files only.')
    p.add_argument('--allow-partial',action='store_true',help='Permit proceeding when physical files have read/processing errors; not recommended.')
    a=p.parse_args()
    if a.min_n<4 or a.block<2: p.error('min-n must be >=4 and block >=2')
    if a.stage in ('prepare','all'):prepare(a)
    if a.stage in ('screen','all'):screen(a)
    if a.stage in ('swan-longitudinal','all'):swan_longitudinal(a)
    if a.stage == 'compare' or (a.stage == 'all' and a.extra_reports):
        compare(a)


if __name__=='__main__':cli()
