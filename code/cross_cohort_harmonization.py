#!/usr/bin/env python3
"""Prepare codebook review tables, harmonize candidate pairs and optionally rescore approved corrections."""
from __future__ import annotations
import argparse
import csv
from collections import defaultdict, Counter
import difflib
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import sqlite3
import sys
import traceback
import unicodedata
from types import SimpleNamespace

import numpy as np
import pandas as pd

VERSION = '9.0.0'
TRUE={'1','true','yes','y','approved'}
CANDIDATE_CLASSES={'direct_symptom_candidate','possible_symptom_review','conditional_symptom_candidate'}
IGNORE_WORDS=set('a an and are as at be been by did do does during ever experienced feeling felt for from had has have how i in is it its last many much of on or over past question q reported reports symptom symptoms than that the these they this to was were what when whether which who with within you your frequency freq rate rated rating number times time days day weeks week month months often ever'.split())
REPL={'head aches':'headache','head aches':'headache','headaches':'headache','back aches':'backache','backaches':'backache',
      'hot flashes':'hot flash','hot flushes':'hot flash','night sweats':'night sweat','heart palpitations':'palpitation',
      'waking up':'wake','woke up':'wake','difficulty sleeping':'sleep difficulty','trouble sleeping':'sleep difficulty',
      'irritable':'irritability','irritableness':'irritability','dizzy':'dizziness','nauseous':'nausea'}


def norm(x):
    s=unicodedata.normalize('NFKD',str(x or '')).lower()
    s=''.join(a for a in s if not unicodedata.combining(a))
    s=re.sub(r'[^a-z0-9]+',' ',s)
    s=' '.join(s.split())
    for a,b in sorted(REPL.items(),key=lambda p:-len(p[0])):
        s=re.sub(r'\b'+re.escape(a)+r'\b',b,s)
    return s


def canonical(x):
    s=norm(x)
    s=re.sub(r'\b(?:q\d+[a-z]?|past \d+ (?:day|week|month)s?|last \d+ (?:day|week|month)s?)\b',' ',s)
    return ' '.join(w for w in s.split() if w not in IGNORE_WORDS)


def is_true(x):return str(x).strip().lower() in TRUE

def json_numpy_scalar(value):
    """Convert NumPy scalar types to native JSON-compatible Python values."""
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'Object of type {type(value).__name__} is not JSON serializable')


def write_json(path,data):Path(path).write_text(json.dumps(data,indent=2,default=json_numpy_scalar))

def safe_path(root,relative):
    path=(root/relative).resolve()
    if not path.is_relative_to(root.resolve()):raise ValueError('Unsafe relative file path '+str(relative))
    return path

def assert_cols(df, cols, name):
    miss=set(cols)-set(df.columns)
    if miss:raise ValueError(f'{name} missing required columns: {sorted(miss)}')

def read_csv(path):return pd.read_csv(path,dtype=str,keep_default_na=False,low_memory=False)

def require_inputs(args,stage):
    if stage=='prepare':
        for p in [args.qc_dir/'full_variable_review_v8.csv',args.qc_dir/'feature_review_v8.csv']:
            if not p.exists():raise FileNotFoundError(p)
    if stage=='harmonize':
        for p in [args.qc_dir/'feature_review_v8.csv',args.qc_dir/'v8_filter_summary.json']:
            if not p.exists():raise FileNotFoundError(p)
        if not list((args.qc_dir/'candidate_pairs').glob('*.csv.gz')):
            raise FileNotFoundError('v8/candidate_pairs/*.csv.gz missing: transfer directory or run v8 filter')


def default_cohort(source,study):
    if source=='SWAN':return 'SWAN'
    if study in {'ICPSR_36532','ICPSR_37083','ICPSR_37095'}:return 'MIDUS_REF'
    if study in {'ICPSR_02760','ICPSR_04652','ICPSR_36346','ICPSR_26841','ICPSR_38529','ICPSR_38837','ICPSR_25281','ICPSR_29282'}:return 'MIDUS_ORIGINAL'
    return 'MIDUS_UNCLASSIFIED'


def level_family(kind):
    s=str(kind).lower().strip()
    if s.startswith('nominal_level'):return s  # categories must NOT be pooled
    if s.startswith('binary'):return 'binary'
    if s.startswith('ordinal'):return 'ordinal'
    if s.startswith('continuous'):return 'continuous'
    return s or 'unknown'


def prepare(args):
    require_inputs(args,'prepare');args.out.mkdir(parents=True,exist_ok=True)
    a=read_csv(args.qc_dir/'full_variable_review_v8.csv')
    f=read_csv(args.qc_dir/'feature_review_v8.csv')
    assert_cols(a,['file','variable','source','study_id','variable_label','value_labels_json','v8_class'],'v8 variable review')
    assert_cols(f,['file','feature','variable','source','study_id','v8_class','v8_loose_concept','v8_measure_kind','v8_recall'],'v8 feature review')
    if a.duplicated(['file','variable']).any():raise ValueError('Ambiguous variable keys in v8 audit')
    if f.duplicated(['file','feature']).any():raise ValueError('Ambiguous derived feature keys: fix collisions before harmonization')
    # Every variable, not just the flagged 3,245 rows; no hidden shortlist.
    cols=['file','variable','source','study_id','variable_label','value_labels_json','v8_class',
          'code_basis','scoring_sentinel_warning','scoring_code_review','v7_eligibility',
          'v7_direction','review_action']
    for c in cols:
        if c not in a:a[c]=''
    review=a[cols].copy()
    review['codebook_approved']=''
    review['override_valid_codes_json']=''
    review['override_reverse']=''
    review['codebook_reference']=''
    review['eligibility_skip_rule_verified']=''
    review['reviewer_notes']=''
    cp=args.out/'scoring_review_ALL_VARIABLES.csv'
    if not cp.exists():review.to_csv(cp,index=False)
    # An additional priority view: it is NOT the eligible universe.
    priority=review.loc[(review.scoring_sentinel_warning.astype(str).str.lower().isin(['true','1'])) |
         (review.scoring_code_review.astype(str).str.lower().isin(['true','1'])) |
         review.review_action.astype(str).str.contains('review',case=False,na=False)]
    if args.extra_reports:
        priority.to_csv(args.out/'scoring_PRIORITY_FOR_REVIEW.csv',index=False)
    # Preserve any user edits; never clobber a reviewed CSV.
    h=f[['file','feature','variable','source','study_id','v8_class','label','v8_loose_concept',
         'v8_measure_kind','v8_recall','v8_strict_item_key','v8_pair_scoring_flag',
         'v8_response_signature','v8_feature_collision']].copy()
    h['automatic_concept']=h.v8_loose_concept.map(canonical)
    h['mapping_approved']=''
    h['verified_concept']=''
    h['verified_measure_family']=''
    h['verified_recall_window']=''
    for c in ['question_verified','codes_verified','direction_verified','eligibility_verified']:
        h[c]=''
    h['codebook_reference']=''
    h['reviewer_notes']=''
    hp=args.out/'harmonization_review_ALL_FEATURES.csv'
    if not hp.exists():h.to_csv(hp,index=False)
    # Make a scalable, provisional cross-source candidate-link report, based on
    # ALL symptom-candidate concept labels. It is not a clinical ontology.
    suggest_cross_source(f,args.out/'cross_source_question_SUGGESTIONS.csv.gz',args.suggestion_min_similarity)
    summ={'version':VERSION,'inventory_rows_reviewable':len(a),'screened_features_reviewable':len(f),
          'automatic_class_counts':a.v8_class.value_counts().to_dict(),
          'reviewed_overrides_applied':0,
          'warning':'No codebook confirmation was inferred from automatic labels. Review templates are not overwritten.'}
    write_json(args.out/'v9_prepare_summary.json',summ)
    print('[prepare]',json.dumps(summ,indent=2),flush=True)


def suggest_cross_source(features,path,threshold):
    q=features.loc[features.v8_class.isin(CANDIDATE_CLASSES),['source','v8_loose_concept','v8_measure_kind','v8_recall']].copy()
    q['concept']=q.v8_loose_concept.map(canonical)
    q=q[q.concept.ne('')]
    a=sorted(set(q.loc[q.source=='SWAN','concept']))
    b=sorted(set(q.loc[q.source=='MIDUS','concept']))
    invert=defaultdict(set)
    for phrase in b:
        for w in set(phrase.split()):
            if len(w)>2 and w not in IGNORE_WORDS:invert[w].add(phrase)
    path.parent.mkdir(exist_ok=True,parents=True)
    n=0
    with gzip.open(path,'wt',newline='') as h:
        writer=csv.writer(h)
        writer.writerow(['swan_concept','midus_concept','string_similarity','token_overlap','match_type','verification_status'])
        for s in a:
            toks=set(s.split());cand=set()
            for w in toks:cand.update(invert.get(w,()))
            for t in sorted(cand):
                other=set(t.split());j=len(toks&other)/len(toks|other)
                sm=difflib.SequenceMatcher(None,s,t).ratio()
                if s==t or max(sm,j)>=threshold:
                    writer.writerow([s,t,round(sm,4),round(j,4),'exact_lexical' if s==t else 'fuzzy_candidate','NOT_CODEBOOK_VERIFIED'])
                    n+=1
    print(f'[suggestions] {len(a)} SWAN / {len(b)} MIDUS distinct candidate labels; {n} lexical suggestions',flush=True)


def read_harmonization(args):
    template=args.harmonization_review or args.out/'harmonization_review_ALL_FEATURES.csv'
    if not template.exists():raise FileNotFoundError('Run --stage prepare first, then use review file: '+str(template))
    h=read_csv(template)
    req=['file','feature','v8_class','automatic_concept','mapping_approved','verified_concept',
         'question_verified','codes_verified','direction_verified','eligibility_verified',
         'codebook_reference']
    assert_cols(h,req,'harmonization review')
    if h.duplicated(['file','feature']).any():raise ValueError('Duplicate file/feature review rows')
    f=read_csv(args.qc_dir/'feature_review_v8.csv')
    if f.duplicated(['file','feature']).any():raise ValueError('v8 feature collisions unresolved')
    hm=h.set_index(['file','feature'],drop=False)
    out={};approved=0
    for r in f.to_dict('records'):
        k=(r['file'],r['feature'])
        if k not in hm.index:raise ValueError(f'Missing feature in review template: {k}')
        m=hm.loc[k]
        verify=is_true(m['mapping_approved'])
        if verify:
            checks=['question_verified','codes_verified','direction_verified','eligibility_verified']
            if not all(is_true(m[c]) for c in checks):
                raise ValueError(f'Approved mapping requires all 4 checks: {k}')
            if not m['verified_concept'].strip() or not m['codebook_reference'].strip():
                raise ValueError(f'Approved mapping requires verified_concept and codebook_reference: {k}')
            approved+=1
        label=m['verified_concept'] if verify else m['automatic_concept']
        concept=canonical(label)
        family=m.get('verified_measure_family','').strip() if verify else ''
        recall=m.get('verified_recall_window','').strip() if verify else ''
        family=norm(family).replace(' ','_') if family else level_family(r.get('v8_measure_kind',''))
        recall=norm(recall).replace(' ','_') if recall else r.get('v8_recall','unspecified')
        class_name=r.get('v8_class','')
        out[k]={'concept':concept,'family':family,'recall':recall,
                'candidate':class_name in CANDIDATE_CLASSES,
                'approved':verify,'warning':is_true(r.get('v8_pair_scoring_flag')) or is_true(r.get('v8_feature_collision')),
                'question':r.get('label',''), 'v8_class':class_name,
                'strict_key':r.get('v8_strict_item_key',''),
                'source':r.get('source',''),'study_id':r.get('study_id','')}
    return out,approved


def str_bool(v):return '1' if v else '0'


def cohort_summary(rows):
    # A study may contain several items mapped to the same provisional concept.
    # Aggregate equally over PHYSICAL FILES, not raw (potentially duplicated)
    # question pairs. Report ambiguity; no independent meta-analysis is implied.
    groups=defaultdict(list)
    for row in rows:groups[row['cohort']].append(row)
    out={};alln=0;anywarn=False;allverified=True;allscales=set();allrecalls=set();ambiguous=False
    for cohort,rs in groups.items():
        by_file=defaultdict(list)
        for x in rs:by_file[x['file']].append(x)
        ambiguities=sum(len(z)>1 for z in by_file.values())
        ambiguous|=ambiguities>0
        file_medians=np.array([np.median([z['r'] for z in same]) for same in by_file.values()],dtype=float)
        scales=set(r['scale_pair'] for r in rs)
        recalls=set(r['recall_pair'] for r in rs)
        allscales|=scales;allrecalls|=recalls
        anywarn|=any(r['warning'] for r in rs)
        allverified&=all(r['verified'] for r in rs) and ambiguities==0
        alln+=len(rs)
        out[cohort]={'median_r':float(np.median(file_medians)),'min_r':float(np.min(file_medians)),
                     'max_r':float(np.max(file_medians)),'n_pair_contexts':len(rs),
                     'n_distinct_files':len(by_file),'files_with_multiple_matching_items':ambiguities,
                     'n_q_below_0_05':sum(np.isfinite(r['q']) and r['q']<0.05 for r in rs),
                     'min_n':min(r['n'] for r in rs),
                     'within_cohort_sign_conflict':bool(np.any(file_medians>0) and np.any(file_medians<0))}
    effect=[z['median_r'] for z in out.values()]
    samedir=bool(all(x>0 for x in effect) or all(x<0 for x in effect))
    independent='MIDUS_ORIGINAL' in out and 'MIDUS_REF' in out
    return out,alln,anywarn,allverified,allscales,allrecalls,samedir,independent,ambiguous


def store_result(writer,group,kind):
    if len(group)<2:return False
    out,n,warn,verified,scales,recalls,samedir,independent,ambiguous=cohort_summary(group)
    if len(out)<2:return False
    head=group[0]
    st=('MULTIPLE_CANDIDATE_QUESTIONS_PER_PHYSICAL_FILE' if ambiguous else
        ('CODEBOOK_CHECKS_RECORDED' if verified and not warn and len(scales)==1 and len(recalls)==1 else 'UNVERIFIED_OR_SCORING_REVIEW'))
    row=[head['concept_pair'],head['label_a'],head['label_b'],head['instrument'],head['analysis'],
         ';'.join(sorted(out)),len(out),str_bool(independent),str_bool('SWAN' in out and ('MIDUS_ORIGINAL' in out or 'MIDUS_REF' in out)),
         str_bool(samedir),n,str_bool(warn),str_bool(verified),str_bool(ambiguous),len(scales),len(recalls),st,
         out.get('SWAN',{}).get('median_r',''),out.get('MIDUS_ORIGINAL',{}).get('median_r',''),out.get('MIDUS_REF',{}).get('median_r',''),
         json.dumps(out,sort_keys=True,default=json_numpy_scalar),kind]
    writer.writerow(row)
    return True


def compare_db(con,args,strict):
    label='scale_recall_aligned' if strict else 'related_measurement_review'
    outpath=args.out/(f'v9_{label}_cross_cohort_candidates.csv.gz')
    # Strict key keeps response family and recall for BOTH symptoms. Related key
    # includes all distinct measurements but explicitly reports incompatibility.
    field='strict_id' if strict else 'related_id'
    sql=f'''SELECT {field},concept_pair,label_a,label_b,instrument,analysis,cohort,file,r,n,q,warning,verified,scale_pair,recall_pair
             FROM contexts WHERE {field}<>'' ORDER BY {field},cohort,file'''
    cols=['concept_pair','concept_a','concept_b','instrument','analysis','cohorts','n_cohorts',
          'independent_original_refresher','includes_SWAN_MIDUS','same_direction','n_file_contexts',
          'any_scoring_warning','all_items_metadata_checks_verified','multiple_items_same_concept_in_file','n_scale_combinations','n_recall_combinations',
          'review_status','SWAN_median_r','MIDUS_ORIGINAL_median_r','MIDUS_REF_median_r',
          'per_cohort_descriptive_contexts_json','matching_tier']
    last=None;rows=[];count=0;cohort_pairs=Counter()
    with gzip.open(outpath,'wt',newline='') as h:
        w=csv.writer(h);w.writerow(cols)
        def flush():
            nonlocal count
            if store_result(w,rows,label):
                count+=1
        for x in con.execute(sql):
            key=x[0]
            if last is not None and key!=last:flush();rows=[]
            last=key
            rows.append({'concept_pair':x[1],'label_a':x[2],'label_b':x[3],
                         'instrument':x[4],'analysis':x[5],'cohort':x[6],
                         'file':x[7],'r':float(x[8]),'n':int(x[9]),
                         'q':float(x[10]) if x[10] is not None else float('nan'),
                         'warning':bool(x[11]),'verified':bool(x[12]),
                         'scale_pair':x[13],'recall_pair':x[14]})
        if rows:flush()
    return count


def harmonize(args):
    require_inputs(args,'harmonize');args.out.mkdir(exist_ok=True,parents=True)
    m,approved=read_harmonization(args)
    paths=sorted((args.qc_dir/'candidate_pairs').glob('*.csv.gz'))
    coverage=read_csv(args.qc_dir/'v8_per_file_pair_coverage.csv')
    if len(paths)!=len(coverage):raise ValueError(f'Candidate pair coverage incomplete: {len(paths)} files, coverage {len(coverage)}')
    expected=set(coverage.pair_file.map(lambda z:Path(z).name))
    if expected!={x.name for x in paths}:raise ValueError('Candidate pair names disagree with v8 coverage audit')
    db=args.out/'v9_work.sqlite';db.unlink(missing_ok=True)
    con=sqlite3.connect(db)
    con.execute('PRAGMA journal_mode=OFF');con.execute('PRAGMA synchronous=OFF');con.execute('PRAGMA temp_store=FILE')
    con.execute('''CREATE TABLE contexts(strict_id TEXT,related_id TEXT,concept_pair TEXT,label_a TEXT,label_b TEXT,
        instrument TEXT,analysis TEXT,cohort TEXT,file TEXT,r REAL,n INTEGER,q REAL,warning INTEGER,verified INTEGER,scale_pair TEXT,recall_pair TEXT)''')
    outpairs=args.out/'v9_all_candidate_pair_QC.csv.gz'
    qc_cols=['file','source','study_id','cohort_group','instrument','analysis','variable_a','variable_b','feature_a','feature_b','v9_concept_a','v9_concept_b',
             'v9_measure_family_a','v9_measure_family_b','v9_recall_a','v9_recall_b','r','n_observations','p_value',
             'q_fdr_within_file','v9_scoring_or_collision_warning','v9_both_mapping_approved','v9_potential_same_concept',
             'v9_stage','v9_harmonization_status']
    first=True;counts=Counter();per_file=[]
    try:
        with gzip.open(outpairs,'wt',newline='') as hout:
            for ix,p in enumerate(paths,1):
                local=Counter()
                for d in pd.read_csv(p,chunksize=args.chunk,low_memory=False):
                    if d.empty:continue
                    assert_cols(d,['file','feature_a','feature_b','r','n_observations','cohort_group','instrument','analysis','p_value','q_fdr_within_file'],p.name)
                    rel=str(d.file.iloc[0])
                    if d.file.nunique()!=1:raise ValueError('Mixed files in '+p.name)
                    local['original_candidate_rows']+=len(d)
                    k1=d.feature_a.astype(str).map(lambda x:m.get((rel,x)))
                    k2=d.feature_b.astype(str).map(lambda x:m.get((rel,x)))
                    if k1.isna().any() or k2.isna().any():raise ValueError('Unmapped features in '+p.name)
                    a=k1.tolist();b=k2.tolist()
                    d['v9_concept_a']=[x['concept'] for x in a];d['v9_concept_b']=[x['concept'] for x in b]
                    d['v9_measure_family_a']=[x['family'] for x in a];d['v9_measure_family_b']=[x['family'] for x in b]
                    d['v9_recall_a']=[x['recall'] for x in a];d['v9_recall_b']=[x['recall'] for x in b]
                    d['v9_scoring_or_collision_warning']=[x['warning'] or y['warning'] for x,y in zip(a,b)]
                    d['v9_both_mapping_approved']=[x['approved'] and y['approved'] for x,y in zip(a,b)]
                    d['v9_potential_same_concept']=[not x['concept'] or not y['concept'] or x['concept']==y['concept'] for x,y in zip(a,b)]
                    d['v9_stage']='original_v8_aggregate_NO_RESCORING'
                    d['v9_harmonization_status']='PROVISIONAL_UNLESS_ALL_REVIEW_CHECKS_COMPLETE'
                    d[qc_cols].to_csv(hout,index=False,header=first)
                    first=False
                    rs=[]
                    for row,x,y in zip(d.itertuples(index=False),a,b):
                        local['exported_rows']+=1
                        if x['concept']==y['concept'] or not x['concept'] or not y['concept']:
                            local['self_or_unmapped_concept']+=1;continue
                        r=float(row.r) if pd.notna(row.r) else float('nan')
                        nn=float(row.n_observations) if pd.notna(row.n_observations) else float('nan')
                        if not np.isfinite(r) or not np.isfinite(nn):
                            local['missing_effect_or_n']+=1;continue
                        if x['concept']<y['concept']:xx,yy=x,y
                        else:xx,yy=y,x
                        pair=f"{xx['concept']}||{yy['concept']}"
                        scale=f"{xx['family']}||{yy['family']}";rec=f"{xx['recall']}||{yy['recall']}"
                        # Includes effect family, to avoid mixing between and within-person results.
                        base=f"{row.instrument}§{row.analysis}§{pair}"
                        strict=base+'§'+scale+'§'+rec
                        warning=x['warning'] or y['warning']
                        verified=x['approved'] and y['approved']
                        q=float(row.q_fdr_within_file) if pd.notna(row.q_fdr_within_file) else None
                        rs.append((strict,base,pair,xx['concept'],yy['concept'],str(row.instrument),str(row.analysis),
                                   str(row.cohort_group),rel,r,int(nn),q,int(warning),int(verified),scale,rec))
                    if rs:
                        con.executemany('INSERT INTO contexts VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',rs)
                        local['compared_rows']+=len(rs)
                con.commit()
                counts.update(local);per_file.append({'pair_file':p.name,**local})
                print(f'[harmonize {ix}/{len(paths)}] {p.name}: {local["exported_rows"]:,} pair rows',flush=True)
            if first:pd.DataFrame(columns=qc_cols).to_csv(hout,index=False)
        con.execute('CREATE INDEX ix_strict ON contexts(strict_id,cohort)')
        con.execute('CREATE INDEX ix_related ON contexts(related_id,cohort)')
        con.commit()
        strict=compare_db(con,args,True)
        related=compare_db(con,args,False)
        pd.DataFrame(per_file).fillna(0).to_csv(args.out/'v9_pair_file_coverage.csv',index=False)
        summ={'version':VERSION,'v8_candidate_pair_files':len(paths),'v8_candidate_pair_records':int(counts['original_candidate_rows']),
              'retained_full_pair_qc_records':int(counts['exported_rows']),
              'pair_records_with_distinct_named_concepts':int(counts['compared_rows']),
              'same_or_unmapped_concept_pairs_kept_in_qc_not_compared':int(counts['self_or_unmapped_concept']),
              'scale_recall_aligned_cross_cohort_candidate_groups':strict,
              'related_measurement_cross_cohort_review_groups':related,
              'features_with_manual_mapping_approvals':approved,
              'warning':'No clinical or codebook validation is inferred from lexicon matches; scoring changes require reanalysis, and repeated-wave cohort effects are descriptive.'}
        write_json(args.out/'v9_harmonization_summary.json',summ)
        print('[harmonize]',json.dumps(summ,indent=2),flush=True)
    finally:
        con.close()
        if not args.keep_db:db.unlink(missing_ok=True)


def validated_corrections(args):
    p=args.scoring_review or args.out/'scoring_review_ALL_VARIABLES.csv'
    if not p.exists():raise FileNotFoundError('Run --stage prepare and edit scoring template first: '+str(p))
    d=read_csv(p)
    cols=['file','variable','codebook_approved','override_valid_codes_json','override_reverse','codebook_reference','eligibility_skip_rule_verified']
    assert_cols(d,cols,'scoring review')
    if d.duplicated(['file','variable']).any():raise ValueError('Duplicate scoring corrections')
    approved=d.loc[d.codebook_approved.map(is_true)].copy()
    if approved.empty:return []
    result=[]
    for r in approved.to_dict('records'):
        valid=r['override_valid_codes_json'].strip();rev=r['override_reverse'].strip()
        if not r['codebook_reference'].strip() or not is_true(r['eligibility_skip_rule_verified']):
            raise ValueError(f'Approved scoring override requires codebook reference and verified skip rule: {r["file"]} {r["variable"]}')
        if not valid and rev not in ('0','1'):
            raise ValueError(f'No scoring correction supplied for approved item {r["file"]} {r["variable"]}')
        if valid:
            try:vals=json.loads(valid)
            except Exception as e:raise ValueError(f'Invalid JSON for {r["variable"]}: {e}') from e
            if not isinstance(vals,list) or len(set(vals))<2 or any(isinstance(v,bool) or not isinstance(v,(float,int)) or not np.isfinite(v) for v in vals):
                raise ValueError(f'Valid codes must be a list of >=2 finite numbers for {r["variable"]}')
        if rev and rev not in ('0','1'):raise ValueError('override_reverse must be 0, 1, or blank')
        result.append(r)
    return result


def load_discovery_engine(script):
    if not script.exists():raise FileNotFoundError('v7.2 code required for exact scoring: '+str(script))
    spec=importlib.util.spec_from_file_location('association_discovery_engine',script)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def rescore(args):
    # Recompute whole PHYSICAL FILE family when a scored variable changes.
    # This is necessary because categorical recoding can add/remove features;
    # do NOT try to patch r alone or leave stale BH q-values behind.
    approved=validated_corrections(args)
    collision_files=set()
    if args.fix_collisions:
        collision_manifest=args.qc_dir/'feature_name_collisions_REQUIRE_RESCREEN.csv'
        if not collision_manifest.exists():raise FileNotFoundError(collision_manifest)
        coltab=read_csv(collision_manifest)
        if 'file' not in coltab:raise ValueError('Collision manifest missing file')
        collision_files=set(coltab.file)
    if not approved and not collision_files:
        print('[rescore] No codebook-approved scoring changes. Original coefficients left unchanged.',flush=True)
        write_json(args.out/'v9_rescoring_status.json',{'approved_corrections':0,'status':'NO_CORRECTIONS_APPLIED'})
        return
    discovery_engine=load_discovery_engine(args.discovery_script)
    # Fix v7's sign-stripping slug not just in pair metadata but also in the
    # SWAN longitudinal reconstruction, which calls the same slug function.
    original_slug=discovery_engine.slug
    def signed_slug(value):
        text=str(value).strip()
        if re.fullmatch(r'-\d+(?:\.\d+)?',text):
            return 'negative_'+original_slug(text[1:])
        return original_slug(text)
    discovery_engine.slug=signed_slug
    if not (args.discovery_dir/'file_coverage.csv').exists():raise FileNotFoundError('Missing v7 file_coverage.csv')
    out=args.out/'corrected_v7'
    if out.exists():raise FileExistsError(f'{out} exists: remove only after verifying or use a new --out; original v7 remains untouched')
    build=args.out/'corrected_v7.building'
    if build.exists():raise FileExistsError(f'Interrupted previous build at {build}; inspect it before retrying')
    tab=read_csv(args.discovery_dir/'full_variable_audit.csv')
    score=read_csv(args.discovery_dir/'field_scoring_audit.csv')
    feat=read_csv(args.discovery_dir/'feature_eligibility_audit.csv')
    cov=read_csv(args.discovery_dir/'file_coverage.csv')
    assert_cols(tab,['file','variable','analysis_role','source','study_id'],'v7 audit')
    if tab.duplicated(['file','variable']).any():raise ValueError('Ambiguous original metadata')
    changed=defaultdict(list)
    original_keys=set(zip(tab.file,tab.variable))
    for rel in collision_files:changed[rel]=[]
    for r in approved:
        key=(r['file'],r['variable'])
        if key not in original_keys:raise ValueError(f'Approved override does not belong to original v7 audit: {key}')
        changed[r['file']].append(r)
        hit=(tab.file==r['file'])&(tab.variable==r['variable'])
        if str(tab.loc[hit,'analysis_role'].iat[0]) in ('administrative','excluded'):
            raise ValueError(f'Excluded field cannot be rescored without a separate discovery reclassification: {key}')
        if r['override_valid_codes_json'].strip():tab.loc[hit,'manual_valid_codes_json']=r['override_valid_codes_json'].strip()
        if r['override_reverse'].strip():tab.loc[hit,'manual_reverse']=r['override_reverse'].strip()
        tab.loc[hit,'status']='approved'
    if not set(changed).issubset(set(cov.file)):
        raise ValueError('Corrections include files absent from original coverage')
    # Preflight before writing any output.
    for rel in changed:
        cr=cov.loc[cov.file==rel]
        if len(cr)!=1 or cr.reason.iloc[0]!='analyzed':
            raise ValueError(f'Only analyzed files can be rescored: {rel}')
        if not (args.data/rel).exists():raise FileNotFoundError(args.data/rel)
    build.mkdir(parents=True);(build/'pairs').mkdir()
    # Symlink unchanged large compressed pair files instead of copying GBs.
    changed_pair_names=set()
    for r in cov.to_dict('records'):
        if r.get('reason')!='analyzed':continue
        p=r['pair_file'];orig=args.discovery_dir/p
        if not orig.exists():raise FileNotFoundError(orig)
        if r['file'] in changed:changed_pair_names.add(Path(p).name)
        else:(build/p).symlink_to(orig.resolve())
        if is_true(r.get('repeated_records')):
            p2=Path(str(p).replace('_between.csv.gz','_within_daily.csv.gz'))
            orig2=args.discovery_dir/p2
            if not orig2.exists():raise FileNotFoundError(orig2)
            if r['file'] in changed:changed_pair_names.add(p2.name)
            else:(build/p2).symlink_to(orig2.resolve())
    # Construct complete recalculated data and feature audits for changed files.
    new_score=score[~score.file.isin(changed)].to_dict('records')
    new_feat=feat[~feat.file.isin(changed)].to_dict('records')
    cov_records=cov.to_dict('records')
    summaries=[]
    settings=SimpleNamespace(max_categories=args.max_categories,min_prevalence=args.min_prevalence,
                             min_n=args.min_n,block=args.block,threads=args.threads)
    for ri,row in enumerate(cov_records):
        rel=row['file']
        if rel not in changed:continue
        g=tab.loc[tab.file==rel].copy()
        identifier=next((x for x in discovery_engine.IDS.get(row['source'],()) if x in set(g.variable)),None)
        if not identifier:raise ValueError(f'No participant ID for {rel}')
        selected=g.loc[~g.analysis_role.isin(['administrative','excluded'])]
        raw=pd.read_stata(args.data/rel,columns=sorted(set(selected.variable)|{identifier}),
                          convert_categoricals=False,convert_missing=False)
        ids=discovery_engine.normalize_ids(raw[identifier]);keep=ids.notna()
        raw=raw.loc[keep].reset_index(drop=True);ids=ids.loc[keep].reset_index(drop=True)
        X,meta,audit=discovery_engine.score_file(raw,selected,settings)
        # V7.2 applies manual reversal only to ordinal scores. Reject any
        # reversal it would ignore, rather than claiming a correction happened.
        for rr in changed[rel]:
            if rr['override_reverse'].strip():
                found=[z for z in audit if z['variable']==rr['variable']]
                if not found or any(z.get('kind')!='ordinal' for z in found):
                    raise ValueError(f'v7.2 reversal unsupported for this feature kind: {rr["variable"]}; review scoring implementation')
        # v7.2's slug() strips +/- signs, sometimes generating the SAME
        # feature name from negative and positive category levels. Repair
        # collision keys deterministically; do not merge category levels.
        from collections import Counter as C
        duplicated={n for n,c in C(x['feature'] for x in meta).items() if c>1}
        for mm in meta:
            if mm['feature'] in duplicated:
                lev=float(mm['level'])
                tag=('negative_' if lev<0 else 'positive_') + discovery_engine.slug(str(abs(lev)))
                mm['feature']=mm['variable']+'__cat_'+tag
                mm['match']=mm['match'].rsplit('::level_',1)[0]+'::level_'+tag
        if len({z['feature'] for z in meta})!=len(meta):
            raise RuntimeError('Unresolved derived feature-name collision in '+rel)
        new_score.extend(audit)
        freq=C(m['match'] for m in meta)
        for m in meta:
            m['crossmatch_status']='one_to_one_provisional' if freq[m['match']]==1 else 'ambiguous_same_concept_within_file'
            if freq[m['match']]>1:m['match']=''
            new_feat.append({**m,'file':rel,'source':row['source'],'study_id':row['study_id']})
        repeated=bool(ids.duplicated().any())
        inst=discovery_engine.instrument_of(row['study_id'],repeated)
        cohort=discovery_engine.cohort_of(row['source'],row['study_id'],inst)
        context=dict(source=row['source'],study_id=row['study_id'],file=rel,
                     instrument=inst,cohort_group=cohort,analysis='between_person')
        if repeated:
            df=pd.DataFrame(X,columns=range(len(meta)));df['_id']=ids.to_numpy()
            Xm=df.groupby('_id',sort=False).mean(numeric_only=True).to_numpy(dtype=float)
        else:Xm=X
        dest=build/row['pair_file'];dest.parent.mkdir(parents=True,exist_ok=True)
        writer=discovery_engine.StreamedPairWriter(dest)
        nbetween=discovery_engine.calculate_all_pairs(Xm,meta,context,writer,settings,within=False)
        writer.finish();nwithin=0
        if repeated:
            df=pd.DataFrame(X,columns=range(len(meta)));df['_id']=ids.to_numpy()
            count=df['_id'].map(df['_id'].value_counts())
            means=df.groupby('_id',sort=False).transform('mean')
            centered=df.drop(columns=['_id']).sub(means).to_numpy(dtype=float,copy=True)
            centered[(count<2).to_numpy(),:]=np.nan
            p2=Path(str(row['pair_file']).replace('_between.csv.gz','_within_daily.csv.gz'))
            writer2=discovery_engine.StreamedPairWriter(build/p2)
            nwithin=discovery_engine.calculate_all_pairs(centered,meta,context|{'analysis':'within_person_centered_descriptive'},writer2,settings,within=True)
            writer2.finish()
        row['n_pairs_between']=int(nbetween);row['n_pairs_within']=int(nwithin)
        row['n_derived_features']=int(len(meta));row['n_fields_selected']=int(len(selected))
        row['n_people']=int(ids.nunique());row['raw_rows']=int(len(X))
        row['repeated_records']=repeated
        summaries.append({'file':rel,'n_approved_corrections':len(changed[rel]),
                          'n_pairs_between':nbetween,'n_pairs_within':nwithin,
                          'old_pairs_between':cov.loc[cov.file==rel,'n_pairs_between'].iat[0]})
        print(f'[rescore] {rel}: {nbetween:,} between-person; {nwithin:,} within-person; full within-file FDR recomputed',flush=True)
    tab.to_csv(build/'full_variable_audit.csv',index=False)
    if args.extra_reports:
        tab[tab.analysis_role=='putative_symptom'].to_csv(build/'all_putative_symptom_variables.csv',index=False)
    pd.DataFrame(new_score).to_csv(build/'field_scoring_audit.csv',index=False)
    pd.DataFrame(new_feat).to_csv(build/'feature_eligibility_audit.csv',index=False)
    pd.DataFrame(cov_records).to_csv(build/'file_coverage.csv',index=False)
    if (args.discovery_dir/'prepare_summary.json').exists():shutil.copy2(args.discovery_dir/'prepare_summary.json',build/'prepare_summary.json')
    pd.DataFrame(columns=['file','error','traceback']).to_csv(build/'screen_errors.csv',index=False)
    summ={'files_in_inventory':len(cov_records),'analyzed':sum(r['reason']=='analyzed' for r in cov_records),
          'total_between_pairs':sum(int(float(r['n_pairs_between'])) for r in cov_records if r['reason']=='analyzed'),
          'total_within_pairs':sum(int(float(r['n_pairs_within'])) for r in cov_records if r['reason']=='analyzed'),
          'errors':0,'files_with_a_coverage_record':len(cov_records),'full_inventory_rows':len(tab),
          'scope':'all-measurable',
          'limitations':['Original unchanged files linked to original v7.2 results. Corrected physical files fully rescreened.',
                         'Corrected coefficients are codebook-review dependent. Between-person BH recomputed for each corrected physical file.',
                         'Diary within-person correlations descriptive and retain no iid p-values.']}
    write_json(build/'screen_summary.json',summ)
    # Original SWAN longitudinal data are unaffected if no SWAN file is corrected.
    original_swan=args.discovery_dir/'pairs/SWAN_all_consecutive_visit_changes.csv.gz'
    if any(cov.loc[cov.file==rel,'source'].iat[0]=='SWAN' for rel in changed):
        # Run whole SWAN longitudinal calculation on corrected metadata; it reads
        # the original source rows and updates derived scores, never touches v7.
        swargs=SimpleNamespace(root=args.data,out=build,inventory=args.inventory,
             triage=args.triage,scope='all-measurable',min_n=args.min_n,block=args.block,threads=args.threads,
             max_categories=args.max_categories,min_prevalence=args.min_prevalence,min_wave_stems=args.min_wave_stems)
        discovery_engine.swan_longitudinal(swargs)
    elif original_swan.exists():
        (build/'pairs'/original_swan.name).symlink_to(original_swan.resolve())
        for fname in ('swan_longitudinal_summary.json','swan_longitudinal_review.csv'):
            orig=args.discovery_dir/fname
            if orig.exists():(build/fname).symlink_to(orig.resolve())
    write_json(build/'v9_correction_provenance.json',{'n_corrected_files':len(changed),'n_approved_variables':len(approved),'n_collision_files':len(collision_files),
         'corrected_files':summaries,'engine':str(args.discovery_script),'negative_category_feature_name_fix':True,
         'warning':'Original v7 and v8 outputs unchanged; rerun v8 audit+filter+replicate against this corrected overlay. Matching only aligns candidate concepts, scale families and recall windows, not questionnaire equivalence.'})
    build.rename(out)
    write_json(args.out/'v9_rescoring_status.json',{'status':'COMPLETE','n_corrected_files':len(changed),
        'n_corrected_variables':len(approved),'collision_files_recomputed':len(collision_files),'corrected_v7_overlay':str(out),'next_action':'rerun measurement_quality_control.py --stage all --discovery-dir corrected_v7 using a new QC output directory'})
    print('[rescore] Corrected overlay created:',out,flush=True)


def cli():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--extra-reports", action="store_true", help="Write additional review tables.")
    p.add_argument('--stage',choices=['prepare','harmonize','rescore','all'],default='all')
    p.add_argument('--discovery-dir','--v7',dest='discovery_dir',type=Path,default=Path('results/association_discovery'))
    p.add_argument('--qc-dir','--v8',dest='qc_dir',type=Path,default=Path('results/measurement_quality_control'))
    p.add_argument('--data',type=Path,default=Path('data'))
    p.add_argument('--out',type=Path,default=Path('results/cross_cohort_harmonization'))
    p.add_argument('--harmonization-review',type=Path,default=None)
    p.add_argument('--scoring-review',type=Path,default=None)
    p.add_argument('--discovery-script','--v7-script',dest='discovery_script',type=Path,default=Path(__file__).resolve().with_name('association_discovery.py'))
    p.add_argument('--inventory',type=Path,default=Path('results/cross_dataset_inventory/all_variables.csv'))
    p.add_argument('--triage',type=Path,default=Path('results/symptom_discovery_v5/all_candidate_triage.csv'))
    p.add_argument('--chunk',type=int,default=50000)
    p.add_argument('--suggestion-min-similarity',type=float,default=0.66)
    p.add_argument('--min-n',type=int,default=80)
    p.add_argument('--block',type=int,default=80)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--max-categories',type=int,default=12)
    p.add_argument('--min-prevalence',type=float,default=.01)
    p.add_argument('--min-wave-stems',type=int,default=20)
    p.add_argument('--keep-db',action='store_true')
    p.add_argument('--fix-collisions',action='store_true',help='Recompute flagged feature-name-collision files with distinct level IDs, even without approved codebook correction')
    a=p.parse_args()
    if a.chunk<1 or not(0<=a.suggestion_min_similarity<=1):p.error('Invalid --chunk or --suggestion-min-similarity')
    a.out.mkdir(parents=True,exist_ok=True)
    if a.stage in ('prepare','all'):prepare(a)
    if a.stage in ('harmonize','all'):harmonize(a)
    if a.stage=='rescore':rescore(a)

if __name__=='__main__':cli()
