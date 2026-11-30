#!/usr/bin/env python3
"""Classify variables and audit pairwise correlations."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import sys
import time
import unicodedata
import warnings

import numpy as np
import pandas as pd

VERSION='8.0.0'
KEYS=['file','variable']
REQUIRED_AUDIT={'file','variable','variable_label','value_labels_json','analysis_role','source','study_id'}
REQUIRED_FEATURE={'file','feature','variable','kind','role','concept','mapping_status','code_basis','direction','crossmatch_status'}
REQUIRED_SCORE={'file','variable','reason','code_basis','suspected_unlabelled_sentinel'}

# Distinct from blanket substring search: words like job difficulty, economic
# stress, tests of cognition, dates, and medications aren't direct symptoms.
SYM=re.compile(r"\b(?:aches?|aching|backache|headaches?|migraine|pain(?:ful|s)?|soreness|sore|stiffness|stiff|cramps?|fatigue|fatigued|tiredness|tired|exhaustion|nausea|nauseous|vomit(?:ing)?|diarrh(?:ea|oea)|constipat(?:ion|ed)|bloat(?:ing)?|heartburn|acid reflux|poor appetite|loss of appetite|dizziness|dizzy|vertigo|hot flash(?:es)?|flushes|night sweats?|sweating|chills?|fever|palpitations?|racing heart|chest tightness|chest pain|shortness of breath|breathlessness|wheez(?:e|ing)|cough(?:ing)?|urinary leakage|urine leakage|incontinence|burning urination|vaginal dryness|dry vagina|vaginal itching|spotting|menstrual cramps?|period pain|insomnia|sleep disturbances?|sleep problems?|trouble (?:falling|staying) asleep|waking (?:up|early)|wake(?:ning|fulness)?|restless sleep|trouble sleeping|difficulty sleeping|unable to sleep|sleep quality|nervousness|nervous|anxiety|anxious|panic|irritab(?:ility|le)|angry|anger|sadness|sad|depress(?:ed|ion)|feeling blue|felt blue|hopelessness|hopeless|feeling upset|felt upset|loneliness|lonely|mood swings?|mood changes?|forgetfulness|forgetful|memory problems?|memory loss|difficulty concentrating|trouble concentrating|poor concentration|muscle weakness|weakness|numbness|tingling|joint pain|muscle soreness|swelling|itching|rash|sore throat|dry eyes|blurry vision|blurred vision)\b",re.I)
# Strong negative evidence overrides symptom words only for *direct* classification;
# the item is preserved in the full metadata and original v7 pairs.
CONTEXT=re.compile(r"\b(?:employment|employed|unemployed|work\s+load|workload|job|income|earnings|salary|wages?|paying bills?|monthly bills?|financial|money|household|number of (?:children|kids|family|people|relatives)|biological children|living children|children in|spouse|partner employment|married|cohabitation|education|school|degree|occupation|commut|travel|nights? away|flaxseed|diet (?:to|for)|nutritious diet|supplement|antidepressant (?:use|medication)|medication|hormone(?:s)? (?:use|taken|therapy)|drug|prescription|treatment|alcohol|smok(?:e|ing)|cigarettes?|recreational|vaccination|diagnosed by doctor|diagnosed with|physician said|ever been diagnosed|family history|heart disease in family|genetic history|health insurance|insurance|interview(?:er)?|sample identif|batch|serial|study site|reference number|reason for|other reasons? for|used to (?:treat|prevent)|prevent (?:symptoms|illness)|activities? because of|days? missed|reason not|number of insect bites)\b",re.I)
TEST=re.compile(r"\b(?:digit span|digits? backward|digits? forward|word list|recall(?:ed)? number|stop and go|switch task|reaction time|neuropsych|cognitive test|test score|performance score|actigra|activity counts?|average activity|avg activity|avg sleep bouts?|sleep start day|sleep end day|epoch|accelerometer|blood pressure|bmi\b|body mass|waist circumference|blood sample|serum|urine analy|neuro:|autonomic:|hormone level|cortisol|glucose|cholesterol|biomarker|laboratory measure|genetic marker|assay|fractional anisotropy)\b",re.I)
ADMIN=re.compile(r"\b(?:respondent id|participant id|family number|serial number|sample (?:id|identification|number)|interview(?:er)? (?:id|number|date)|start time|end time|birth date|survey version|record id|batch|barcode|visit date|visit number|date results|status of interview|completion status|case number|variable label)\b",re.I)
CONDITIONAL=re.compile(r"\b(?:because of|if (?:sad|depress|worr|sick|pain)|reason for|other reasons?|when sad|when depressed|only if|due to)\b",re.I)
POSITIVE_AFFECT=re.compile(r"\b(?:felt cheerful|feel cheerful|felt happy|felt good spirits|feeling happy|life satisfaction|feel calm|felt calm|feeling energetic|felt energetic)\b",re.I)
SENTINELS={77,88,99,777,888,999,9999,99999}
MISSING=re.compile(r"don't know|dont know|do not know|does not know|\bn/?a\b|refus|missing|inapp|not applic|not asked|unknown|not available|no data|does not have|not interview|skipped|not ascertained|not reported|no response|not done|invalid|not collected|unable to answer",re.I)

def norm(x):
    s=unicodedata.normalize('NFKD',str(x or '')).lower()
    s=''.join(z for z in s if not unicodedata.combining(z))
    s=s.replace('’',"'").replace('&',' and ')
    s=re.sub(r'\b(?:visit|wave)\s*\d+\b',' ',s)
    s=re.sub(r'[^a-z0-9]+',' ',s)
    return ' '.join(s.split())

def question_core(x):
    s=norm(x)
    # Remove only survey-form formatting words, not meaningful symptom distinctions.
    s=re.sub(r'\b(?:past|last) (?:one|two|four|seven|fourteen|thirty|\d+) (?:day|days|weeks|months)\b',' ',s)
    s=re.sub(r'\b(?:frequency|freq)\b',' ',s)
    s=re.sub(r'\s+',' ',s).strip()
    return s

def recall(a,b):
    r=str(a or '').strip().lower()
    if r and r not in ('nan','unspecified','none'):
        return norm(r).replace(' ','_')
    s=norm(b)
    if re.search(r'30 days|thirty days|past month|last month',s):return '30_days'
    if re.search(r'2 weeks|14 days|two weeks',s):return '14_days'
    if re.search(r'12 months|past year|last year',s):return '12_months'
    if re.search(r'7 days|past week|last week',s):return '7_days'
    if re.search(r'today|daily|yesterday',s):return 'daily'
    return 'unspecified'

def parse_labels(s):
    try:
        d=json.loads(s) if isinstance(s,str) else {}
        if not isinstance(d,dict):return []
        return sorted([(float(k),norm(v)) for k,v in d.items() if not MISSING.search(str(v))],key=lambda z:z[0])
    except (ValueError,TypeError):return []

def response_signature(raw):
    d=parse_labels(raw)
    if len(d)<2:return ''
    # The ordered labels + codes must match: comparable categories and direction.
    return hashlib.sha1(json.dumps(d,separators=(',',':')).encode()).hexdigest()[:16]

def digest(s):return hashlib.sha1(s.encode()).hexdigest()[:18]

def verified(row):
    return all(str(row.get(k,'')).strip().lower() in ('1','true','yes','y') for k in ['question_verified','codes_verified','direction_verified','eligibility_verified'])

def classify(row):
    label=str(row.get('variable_label',''))
    n=norm(label)
    old=str(row.get('analysis_role',''))
    status=str(row.get('status','')).strip().lower()
    if status=='excluded' or old=='excluded':return 'excluded','previous_explicit_or_suggested_exclusion'
    if old=='administrative' or ADMIN.search(n):return 'administrative','identifier_or_administration'
    if CONTEXT.search(n):return 'contextual_measure','economic_social_behavioral_or_treatment_context'
    if TEST.search(n):return 'related_objective_measure','test_biomarker_or_device_measure'
    if POSITIVE_AFFECT.search(n):return 'related_affect_measure','positive_affect_not_negative_symptom'
    if SYM.search(n):
        if CONDITIONAL.search(n) or str(row.get('conditional','')).strip().lower() in ('true','1'):
            return 'conditional_symptom_candidate','conditional_question_or_skip_logic'
        return 'direct_symptom_candidate','symptom_or_negative_affect_question_phrase'
    if old=='putative_symptom':return 'possible_symptom_review','legacy_keyword_classification_only'
    return 'other_measurement','not_directly_identified_as_symptom'

def load_audits(discovery_dir):
    paths=[discovery_dir/'full_variable_audit.csv',discovery_dir/'field_scoring_audit.csv',discovery_dir/'feature_eligibility_audit.csv',discovery_dir/'file_coverage.csv',discovery_dir/'screen_summary.json']
    missing=[str(p) for p in paths if not p.is_file()]
    if missing:raise FileNotFoundError('Missing v7 outputs: '+'; '.join(missing))
    inv=pd.read_csv(paths[0],dtype=str,keep_default_na=False,low_memory=False)
    score=pd.read_csv(paths[1],dtype=str,keep_default_na=False,low_memory=False)
    feat=pd.read_csv(paths[2],dtype=str,keep_default_na=False,low_memory=False)
    cov=pd.read_csv(paths[3],dtype=str,keep_default_na=False,low_memory=False)
    sm=json.loads(paths[4].read_text())
    for name,frame,cols in [('inventory',inv,REQUIRED_AUDIT),('scoring',score,REQUIRED_SCORE),('features',feat,REQUIRED_FEATURE)]:
        if not cols.issubset(frame.columns):raise ValueError(f'{name} missing {sorted(cols-set(frame.columns))}')
    for name,frame,cols in [('inventory',inv,KEYS),('scoring',score,KEYS)]:
        if frame.duplicated(cols).any():raise ValueError(f'{name} has duplicate keys {cols}; investigate before merging')
    # v7 can create identical feature names for distinct signed nominal levels
    # (e.g. -1.0 and +1.0). Never silently assign either meaning to the pair.
    feat['v8_feature_collision']=feat.duplicated(['file','feature'],keep=False)
    if int(sm.get('errors',-1))!=0 or int(sm.get('analyzed',-1))!=34 or len(cov)!=34:
        raise ValueError('Expected successfully completed 34-file v7 run; screen_summary or coverage is incomplete')
    return inv,score,feat,cov,sm

def metadata_table(discovery_dir, out, extra_reports=False):
    inv,score,feat,cov,sm=load_audits(discovery_dir)
    out.mkdir(parents=True,exist_ok=True)
    inv['v8_class'],inv['v8_evidence']=zip(*inv.to_dict('records') and [classify(r) for r in inv.to_dict('records')])
    inv['v8_approved']=inv.apply(verified,axis=1)
    inv['item_core']=inv.apply(lambda r:question_core(r.get('question_text') or r['variable_label']),axis=1)
    inv['v8_recall']=inv.apply(lambda r:recall(r.get('recall_period') or r.get('proposed_recall'),r['variable_label']),axis=1)
    inv['v8_response_signature']=inv.value_labels_json.map(response_signature)
    inv['v8_questionnaire_validity']='metadata_only_unverified'
    def merge_status(r):
        if r['v8_approved']:return 'user_reviewed_metadata_checks_only'
        if r['v8_class']=='direct_symptom_candidate':return 'priority_codebook_review'
        if r['v8_class']=='conditional_symptom_candidate':return 'conditional_eligibility_review'
        if r['v8_class']=='possible_symptom_review':return 'manual_classification_review'
        return 'not_a_direct_symptom_candidate'
    inv['review_action']=inv.apply(merge_status,axis=1)
    s=score[KEYS+['reason','code_basis','suspected_unlabelled_sentinel','direction','kind']].rename(columns={'reason':'v7_eligibility','kind':'v7_kind','direction':'v7_direction'})
    inv=inv.merge(s,on=KEYS,how='left',validate='one_to_one')
    inv['scoring_sentinel_warning']=inv.suspected_unlabelled_sentinel.astype(str).str.lower().eq('true')
    inv['scoring_code_review']=inv.code_basis.fillna('').str.contains('unverified|unlabeled|prior_proposal|manual_unverified',case=False,regex=True)
    inv['affected_correlations_need_rescreen']=inv.scoring_sentinel_warning
    inv.to_csv(out/'full_variable_review_v8.csv',index=False)
    rep=inv.loc[inv.scoring_sentinel_warning|((inv.v8_class.isin(['direct_symptom_candidate','conditional_symptom_candidate','possible_symptom_review']))&inv.scoring_code_review),KEYS+['source','study_id','variable_label','v8_class','v7_eligibility','code_basis','v7_direction','suspected_unlabelled_sentinel','review_action']].copy()
    rep['reanalysis_status']='REVIEW_CODES_FIRST_DO_NOT_AUTOCORRECT'
    rep['override_valid_codes_json']=''
    rep['override_reverse']=''
    rep['codebook_page_or_reference']=''
    if extra_reports:
        rep.to_csv(out/'targeted_rescoring_review_manifest.csv',index=False)
    # Distinguish exact repeated question labels from duplicated *measurements*.
    dup=inv[inv.v8_response_signature.ne('')].copy()
    dg=dup.groupby(['file','item_core','v8_response_signature'],dropna=False).filter(lambda x:len(x)>1)
    if extra_reports:
        dg.to_csv(out/'potential_duplicate_questions_WITHIN_FILE.csv',index=False)
    feat.loc[feat.v8_feature_collision].to_csv(out/'feature_name_collisions_REQUIRE_RESCREEN.csv',index=False)
    qc=feat.merge(inv[KEYS+['v8_class','v8_evidence','v8_approved','item_core','v8_recall','v8_response_signature','scoring_sentinel_warning','scoring_code_review','review_action']],on=KEYS,how='left',validate='many_to_one')
    if qc.v8_class.isna().any():raise ValueError('Some feature metadata did not find inventory rows: cannot classify')
    qc.loc[qc.v8_feature_collision,'v8_class']='unresolved_feature_name_collision'
    qc=qc.drop_duplicates(['file','feature'],keep='first').copy()
    def subtype(row):
        k=str(row['kind'])
        if k=='nominal_level':return 'nominal_level_'+norm(row.get('level',''))
        if k in ('binary_numeric','binary_explicit'):return 'binary'
        if k.startswith('ordinal'):return 'ordinal'
        return k
    qc['v8_measure_kind']=qc.apply(subtype,axis=1)
    qc['v8_loose_concept']=qc['concept'].map(norm)
    qc['v8_loose_concept']=qc['v8_loose_concept'].mask(qc['v8_loose_concept'].eq(''),qc['item_core'])
    qc['v8_strict_item_key']=qc.apply(lambda r: digest('|'.join([r.item_core,r.v8_recall,r.v8_measure_kind,r.v8_response_signature]))
         if r.v8_response_signature and r.item_core and r.v8_class in ('direct_symptom_candidate','conditional_symptom_candidate') else '',axis=1)
    # Concept signature is advisory, not a harmonization conclusion.
    qc['v8_loose_key']=qc.apply(lambda r: digest(norm(r.v8_loose_concept)) if r.v8_loose_concept and r.v8_class in ('direct_symptom_candidate','conditional_symptom_candidate','possible_symptom_review') else '',axis=1)
    qc['v8_pair_scoring_flag']=qc.scoring_sentinel_warning.astype(bool)|qc.scoring_code_review.astype(bool)|qc.v8_feature_collision.astype(bool)
    qc['v8_original_mapping']=qc.crossmatch_status
    qc.to_csv(out/'feature_review_v8.csv',index=False)
    # SWAN longitudinal stems: metadata QC for all repeated variables, without
    # assuming the same name guarantees stable meaning or coding over visits.
    sw=inv[inv.source.eq('SWAN')].copy()
    sw['stem']=sw.variable.str.replace(r'(?:10|[0-9])$','',regex=True)
    sw['has_wave_suffix']=sw.variable.str.match(r'^.+(?:10|[0-9])$')
    sw=sw[sw.has_wave_suffix & sw.stem.ne('')]
    if len(sw):
        stem=sw.groupby('stem').agg(n_variable_appearances=('variable','size'),
            n_files=('file','nunique'),
            v8_roles=('v8_class',lambda z:';'.join(sorted(set(z)))),
            n_scoring_warnings=('scoring_sentinel_warning','sum'),
            n_distinct_value_label_signatures=('v8_response_signature','nunique'),
            example_label=('variable_label','first')).reset_index()
        stem['longitudinal_harmonization_status']='UNVERIFIED_REPEAT_STEM_AND_SCALE'
    else:
        stem=pd.DataFrame(columns=['stem','n_files','v8_roles','n_scoring_warnings','example_label'])
    if extra_reports:
        stem.to_csv(out/'swan_longitudinal_stem_review_v8.csv',index=False)

    strict_items=qc[qc.v8_strict_item_key.ne('')].copy()
    groups=strict_items.groupby('v8_strict_item_key').agg(n_features=('feature','size'),n_files=('file','nunique'),n_studies=('study_id','nunique'),n_sources=('source','nunique'),question_examples=('label',lambda a:' | '.join(list(dict.fromkeys(a.astype(str)))[:3])),kind=('v8_measure_kind','first'),recall=('v8_recall','first')).reset_index()
    if extra_reports:
        groups.to_csv(out/'strict_question_groups_v8.csv',index=False)
    summary={'version':VERSION,'inventory_rows':int(len(inv)),'screened_features':int(len(qc)),'v8_class_counts':inv.v8_class.value_counts().to_dict(),'scoring_sentinel_field_warnings':int(inv.scoring_sentinel_warning.sum()),'scoring_review_rows':int(len(rep)),'strict_item_groups':int(len(groups)),'swan_longitudinal_stems_with_metadata':int(len(stem)), 'within_file_duplicate_question_rows':int(len(dg)), 'feature_name_collisions':int(feat.v8_feature_collision.sum()), 'v7_errors':sm['errors'], 'caution':'All classes and matches are metadata-derived and require original questionnaire verification. Missing-code recoding cannot be fixed from aggregates.'}
    (out/'v8_audit_summary.json').write_text(json.dumps(summary,indent=2))
    print('[audit]',json.dumps(summary,indent=2),flush=True)
    return qc, cov

def load_meta(out):
    f=out/'feature_review_v8.csv'
    if not f.exists():raise FileNotFoundError('Run --stage audit first; missing '+str(f))
    a=pd.read_csv(f,dtype=str,keep_default_na=False,low_memory=False)
    if a.duplicated(['file','feature']).any():raise ValueError('Duplicate feature keys in v8 metadata')
    return a

def tier(c):
    if c=='direct_symptom_candidate':return 2
    if c in ('conditional_symptom_candidate','possible_symptom_review'):return 1
    return 0

def correct_bool(series):return series.astype(str).str.lower().isin(['true','1','yes'])

def pair_metadata(z, a):
    # a holds one physical file's feature mappings, including categorical levels.
    for side in ('a','b'):
        for col in ['v8_class','v8_strict_item_key','v8_loose_key','v8_pair_scoring_flag','v8_measure_kind','v8_recall','item_core','label','v8_approved']:
            z[f'{col}_{side}']=z[f'feature_{side}'].map(a[col].to_dict())
    for side in ('a','b'):
        z[f'tier_{side}']=z[f'v8_class_{side}'].map(tier).fillna(0).astype('int8')
    z['v8_pair_tier']=np.where((z.tier_a==2)&(z.tier_b==2),'direct_direct',
                            np.where((z.tier_a>=1)&(z.tier_b>=1),'broad_symptom_candidates','other'))
    z['v8_scoring_warning']=correct_bool(z['v8_pair_scoring_flag_a'])|correct_bool(z['v8_pair_scoring_flag_b'])
    a1=z.v8_strict_item_key_a.astype(str); b1=z.v8_strict_item_key_b.astype(str)
    z['v8_same_question_signature']=(a1.ne('')&a1.eq(b1))
    z['v8_review_priority']=np.select([z.v8_same_question_signature,z.v8_scoring_warning,z.v8_pair_tier.eq('direct_direct')],
             ['POSSIBLE_DUPLICATE_MEASUREMENT','SCORING_REVIEW_NEEDED','DIRECT_SYMPTOMS_METADATA_ONLY'],default='BROAD_UNVERIFIED_CANDIDATES')
    return z

def file_paths(discovery_dir,cov):
    paths=[]
    for r in cov.to_dict('records'):
        if str(r.get('reason'))!='analyzed':continue
        rel=str(r.get('pair_file',''))
        if not rel:raise ValueError('Missing pair_file for analyzed dataset '+r['file'])
        p=discovery_dir/rel
        if not p.exists():raise FileNotFoundError('Missing between-person pairs '+str(p))
        paths.append((p,r['file']))
        # Preserve within-person daily discovery too, and keep it distinct from
        # between-person estimates when comparing studies.
        if str(r.get('repeated_records','')).strip().lower() in ('true','1'):
            wp=Path(str(p).replace('_between.csv.gz','_within_daily.csv.gz'))
            if not wp.exists():raise FileNotFoundError('Missing within-person diary pairs '+str(wp))
            paths.append((wp,r['file']))
    return paths

def pair_filter(discovery_dir,out,chunk, resume=False):
    qc=load_meta(out)
    cov=pd.read_csv(discovery_dir/'file_coverage.csv',dtype=str,keep_default_na=False)
    paths=file_paths(discovery_dir,cov)
    resultdir=out/'candidate_pairs';resultdir.mkdir(exist_ok=True,parents=True)
    feature_index={f:g.set_index('feature',drop=False) for f,g in qc.groupby('file',sort=False)}
    log=[]
    required=['file','feature_a','feature_b','r','n_observations','cohort_group','instrument','analysis','p_value','q_fdr_within_file']
    for i,(path,rel) in enumerate(paths,start=1):
        dest=resultdir/path.name
        checkpoint=dest.with_suffix(dest.suffix+'.done.json')
        if resume and dest.exists() and checkpoint.exists():
            z=json.loads(checkpoint.read_text())
            if z.get('source_size')==path.stat().st_size and z.get('source_mtime_ns')==path.stat().st_mtime_ns:
                log.append(z['stats']);print('[filter skip]',i,rel,flush=True);continue
        if rel not in feature_index:raise KeyError('No feature audit for '+rel)
        meta=feature_index[rel]
        if meta.index.duplicated().any():raise ValueError('Ambiguous feature key for '+rel)
        counts=Counter();first=True
        tmp=dest.with_suffix(dest.suffix+'.tmp')
        if tmp.exists():tmp.unlink()
        with gzip.open(tmp,'wt',newline='') as h:
            for df in pd.read_csv(path,chunksize=chunk,low_memory=False):
                if not set(required).issubset(df.columns):raise ValueError('Pair columns missing in '+str(path))
                counts['all_between_rows']+=len(df)
                # No top-k or significance filtering. All pairs involving two plausible symptom items are retained.
                d=pair_metadata(df,meta)
                if d.v8_class_a.isna().any() or d.v8_class_b.isna().any():
                    raise ValueError('Unmapped pair features in '+str(path))
                all_tiers=d.v8_pair_tier.value_counts().to_dict()
                for k,v in all_tiers.items():counts[k]+=int(v)
                keep=d.v8_pair_tier.ne('other')
                d=d.loc[keep].copy()
                counts['retained_symptom_candidates']+=len(d)
                counts['scoring_warning_pairs']+=int(d.v8_scoring_warning.sum())
                counts['same_question_signature_pairs']+=int(d.v8_same_question_signature.sum())
                # Output still contains all original coefficients and p-values.
                if not d.empty:
                    d.to_csv(h,index=False,header=first)
                    first=False
            if first:
                pd.DataFrame(columns=required+['v8_pair_tier','v8_scoring_warning','v8_review_priority','v8_strict_item_key_a','v8_strict_item_key_b','v8_loose_key_a','v8_loose_key_b']).to_csv(h,index=False)
        tmp.replace(dest)
        stats={'file':rel,'analysis_file_type':'within_daily' if path.name.endswith('_within_daily.csv.gz') else 'between','pair_file':str(dest.relative_to(out)),**counts}
        checkpoint.write_text(json.dumps({'source_size':path.stat().st_size,'source_mtime_ns':path.stat().st_mtime_ns,'stats':stats}))
        log.append(stats);print(f'[filter {i}/{len(paths)}] {rel}: {counts["all_between_rows"]:,} total, {counts["retained_symptom_candidates"]:,} symptom-candidate',flush=True)
    pd.DataFrame(log).fillna(0).to_csv(out/'v8_per_file_pair_coverage.csv',index=False)
    stats={'version':VERSION,'pair_files':len(log),'physical_files':len({r['file'] for r in log}),'total_v7_pair_rows':sum(r.get('all_between_rows',0) for r in log),'between_pair_rows':sum(r.get('all_between_rows',0) for r in log if r['analysis_file_type']=='between'),'within_diary_pair_rows':sum(r.get('all_between_rows',0) for r in log if r['analysis_file_type']=='within_daily'),'symptom_candidate_pair_rows':sum(r.get('retained_symptom_candidates',0) for r in log),'direct_direct_pair_rows':sum(r.get('direct_direct',0) for r in log),'broad_unverified_pair_rows':sum(r.get('broad_symptom_candidates',0) for r in log),'suspected_scoring_problem_pair_rows':sum(r.get('scoring_warning_pairs',0) for r in log),'potential_same_measurement_pair_rows':sum(r.get('same_question_signature_pairs',0) for r in log),'warning':'Filter is classification-only. Original v7 pair files are unchanged. Candidate files include all tested p-values, including nonsignificant and negative correlations.'}
    (out/'v8_filter_summary.json').write_text(json.dumps(stats,indent=2))
    print('[filter]',json.dumps(stats,indent=2),flush=True)

def cohort_name(z):
    return z

def encode_pair(a,b):
    return np.where(a<b,a+'||'+b,b+'||'+a)

def to_db(discovery_dir,out,chunk):
    paths=sorted((out/'candidate_pairs').glob('*.csv.gz'))
    if not paths:raise FileNotFoundError('Run --stage filter first; no candidate pair files')
    cov=pd.read_csv(discovery_dir/'file_coverage.csv',dtype=str,keep_default_na=False)
    expected=len(file_paths(discovery_dir,cov))
    if len(paths)!=expected:raise RuntimeError(f'Incomplete filtered coverage: {len(paths)}/{expected} pair files')
    db=out/'v8_replication_work.sqlite';db.unlink(missing_ok=True)
    con=sqlite3.connect(db)
    con.execute('PRAGMA journal_mode=OFF');con.execute('PRAGMA synchronous=OFF');con.execute('PRAGMA temp_store=FILE')
    con.execute('CREATE TABLE matches (strict_key TEXT, concept_key TEXT, cohort TEXT, instrument TEXT, analysis TEXT, file TEXT, r REAL, n INTEGER, q REAL, warning INTEGER, tier TEXT, approved INTEGER)')
    count=Counter()
    for i,path in enumerate(paths,start=1):
        for df in pd.read_csv(path,chunksize=chunk,low_memory=False):
            if df.empty:continue
            count['candidate_rows']+=len(df)
            aa=df.v8_strict_item_key_a.fillna('').astype(str)
            bb=df.v8_strict_item_key_b.fillna('').astype(str)
            ca=df.v8_loose_key_a.fillna('').astype(str)
            cb=df.v8_loose_key_b.fillna('').astype(str)
            strict=np.where((aa!='')&(bb!='')&(aa!=bb),encode_pair(aa,bb),'')
            loose=np.where((ca!='')&(cb!='')&(ca!=cb),encode_pair(ca,cb),'')
            usable=(strict!='')|(loose!='')
            if not usable.any():continue
            d=df.loc[usable].copy();d['strict']=strict[usable];d['loose']=loose[usable]
            d['cohort']=d.cohort_group.astype(str);d['ins']=d.instrument.astype(str);d['ana']=d.analysis.astype(str)
            d['warning']=correct_bool(d.v8_scoring_warning).astype(int)
            d['approved']=(correct_bool(d.v8_approved_a)&correct_bool(d.v8_approved_b)).astype(int)
            d['r']=pd.to_numeric(d.r,errors='coerce');d['n']=pd.to_numeric(d.n_observations,errors='coerce');d['q']=pd.to_numeric(d.q_fdr_within_file,errors='coerce')
            d=d[d.r.notna()&d.n.notna()]
            con.executemany('INSERT INTO matches VALUES (?,?,?,?,?,?,?,?,?,?,?,?)', ((str(x.strict),str(x.loose),str(x.cohort),str(x.ins),str(x.ana),str(x.file),float(x.r),int(x.n),float(x.q) if pd.notna(x.q) else None,int(x.warning),str(x.v8_pair_tier),int(x.approved)) for x in d[['strict','loose','cohort','ins','ana','file','r','n','q','warning','v8_pair_tier','approved']].itertuples(index=False,name='Pair')))
            count['matched_rows_in_db']+=len(d)
        con.commit()
        print(f'[replicate ingest {i}/{len(paths)}] {path.name}',flush=True)
    con.execute('CREATE INDEX match_strict_cohort ON matches(strict_key,instrument,analysis,cohort)')
    con.execute('CREATE INDEX match_loose_cohort ON matches(concept_key,instrument,analysis,cohort)')
    con.commit()
    return con,db,count

def strict_replicate(con,out):
    lookup=pd.read_csv(out/'feature_review_v8.csv',dtype=str,keep_default_na=False,
                       usecols=['v8_strict_item_key','label','v8_recall','v8_measure_kind'])
    lookup=lookup[lookup.v8_strict_item_key.ne('')].drop_duplicates('v8_strict_item_key').set_index('v8_strict_item_key').to_dict('index')
    outpath=out/'v8_strict_question_cross_cohort_candidates.csv.gz'
    sql='''SELECT strict_key, instrument, analysis, cohort, COUNT(*) n_rows, COUNT(DISTINCT file) n_files,
            AVG(r) mean_r, MIN(r) min_r, MAX(r) max_r, SUM(CASE WHEN q<0.05 THEN 1 ELSE 0 END) n_q05,
            MAX(warning) any_scoring_warning, MIN(approved) all_approved, MIN(n) min_sample_n
            FROM matches WHERE strict_key<>'' GROUP BY strict_key,instrument,analysis,cohort ORDER BY strict_key,instrument,analysis,cohort'''
    cols=['pair_signature','question_a','question_b','recall_a','recall_b','scale_a','scale_b','instrument','analysis','cohorts','n_cohorts','independent_original_refresher','same_direction','effect_range','min_abs_mean_r','min_sample_n','all_approved','has_scoring_warning','review_status','SWAN_mean_r','MIDUS_ORIGINAL_mean_r','MIDUS_REF_mean_r','cohort_file_contexts','q05_contexts']
    nout=0; gkey=None; rows=[]; first=True
    def emit(group,handle):
        nonlocal nout,first
        if len(group)<2:return
        cohorts={r[3]:r for r in group}
        effects=[r[6] for r in group]
        warnings_any=any(int(r[10]) for r in group)
        approved_all=all(int(r[11]) for r in group)
        ka,kb=group[0][0].split('||',1)
        ea,eb=lookup.get(ka,{}),lookup.get(kb,{})
        r_out={'pair_signature':group[0][0],
            'question_a':ea.get('label',''),'question_b':eb.get('label',''),
            'recall_a':ea.get('v8_recall',''),'recall_b':eb.get('v8_recall',''),
            'scale_a':ea.get('v8_measure_kind',''),'scale_b':eb.get('v8_measure_kind',''),
            'instrument':group[0][1],'analysis':group[0][2],
            'cohorts':';'.join(sorted(cohorts)),'n_cohorts':len(cohorts),
            'independent_original_refresher':'MIDUS_ORIGINAL' in cohorts and 'MIDUS_REF' in cohorts,
            'same_direction':all(x>0 for x in effects) or all(x<0 for x in effects),
            'effect_range':max(effects)-min(effects),'min_abs_mean_r':min(abs(x) for x in effects),
            'min_sample_n':min(int(r[12]) for r in group),'all_approved':approved_all,
            'has_scoring_warning':warnings_any,
            'review_status':'SCORING_REVIEW' if warnings_any else ('METADATA_MATCH_NOT_CODEBOOK_VERIFIED' if not approved_all else 'MANUAL_CHECKS_RECORDED'),
            'SWAN_mean_r':cohorts['SWAN'][6] if 'SWAN' in cohorts else '',
            'MIDUS_ORIGINAL_mean_r':cohorts['MIDUS_ORIGINAL'][6] if 'MIDUS_ORIGINAL' in cohorts else '',
            'MIDUS_REF_mean_r':cohorts['MIDUS_REF'][6] if 'MIDUS_REF' in cohorts else '',
            'cohort_file_contexts':sum(int(r[5]) for r in group),'q05_contexts':sum(int(r[9]) for r in group)}
        pd.DataFrame([r_out],columns=cols).to_csv(handle,index=False,header=first)
        first=False;nout+=1
    with gzip.open(outpath,'wt',newline='') as h:
        for row in con.execute(sql):
            k=row[:3]
            if gkey is None:gkey=k
            if k!=gkey:
                emit(rows,h);rows=[];gkey=k
            rows.append(row)
        if rows:emit(rows,h)
        if first:pd.DataFrame(columns=cols).to_csv(h,index=False)
    return nout

def loose_harmonization(con,out):
    look=pd.read_csv(out/'feature_review_v8.csv',dtype=str,keep_default_na=False,usecols=['v8_loose_key','v8_loose_concept'])
    look=look[look.v8_loose_key.ne('')].drop_duplicates('v8_loose_key').set_index('v8_loose_key').v8_loose_concept.to_dict()
    # Broad concept pairs often refer to *different questions*. Keep instrument
    # family separate; report ambiguity and do NOT call these replicated pairs.
    path=out/'v8_loose_concept_harmonization_REVIEW.csv.gz'
    sql='''SELECT concept_key,instrument,analysis,cohort,COUNT(*) n_rows,COUNT(DISTINCT strict_key) n_item_signatures,
            COUNT(DISTINCT file) n_files,AVG(r) mean_r,MIN(r) min_r,MAX(r) max_r,MAX(warning) scoring_warning
            FROM matches WHERE concept_key<>'' GROUP BY concept_key,instrument,analysis,cohort ORDER BY concept_key,instrument,analysis,cohort'''
    cols=['concept_pair_signature','concept_a','concept_b','instrument','analysis','cohort_groups','n_cohorts','original_vs_refresher','SWAN_mean_r','MIDUS_ORIGINAL_mean_r','MIDUS_REF_mean_r','cohort_context_count','max_distinct_strict_item_keys','any_scoring_warning','interpretation']
    nout=0;first=True;gkey=None;rows=[]
    def emit(group,h):
        nonlocal nout,first
        if len(group)<2:return
        by={r[3]:r for r in group}
        ka,kb=group[0][0].split('||',1)
        dat={'concept_pair_signature':group[0][0],'concept_a':look.get(ka,''),'concept_b':look.get(kb,''),'instrument':group[0][1],'analysis':group[0][2],
             'cohort_groups':';'.join(sorted(by)),'n_cohorts':len(group),
             'original_vs_refresher':'MIDUS_ORIGINAL' in by and 'MIDUS_REF' in by,
             'SWAN_mean_r':by['SWAN'][7] if 'SWAN' in by else '',
             'MIDUS_ORIGINAL_mean_r':by['MIDUS_ORIGINAL'][7] if 'MIDUS_ORIGINAL' in by else '',
             'MIDUS_REF_mean_r':by['MIDUS_REF'][7] if 'MIDUS_REF' in by else '',
             'cohort_context_count':sum(int(x[6]) for x in group),
             'max_distinct_strict_item_keys':max(int(x[5]) for x in group),
             'any_scoring_warning':any(int(x[10]) for x in group),
             'interpretation':'CONCEPT_ONLY_NOT_VERIFIED_HARMONIZATION'}
        pd.DataFrame([dat],columns=cols).to_csv(h,index=False,header=first)
        first=False;nout+=1
    with gzip.open(path,'wt',newline='') as h:
        for row in con.execute(sql):
            k=row[:3]
            if gkey is None:gkey=k
            if k!=gkey:emit(rows,h);rows=[];gkey=k
            rows.append(row)
        if rows:emit(rows,h)
        if first:pd.DataFrame(columns=cols).to_csv(h,index=False)
    return nout

def replicate(discovery_dir,out,chunk,keep_db):
    con,db,c=to_db(discovery_dir,out,chunk)
    try:
        strict=strict_replicate(con,out)
        loose=loose_harmonization(con,out)
        total={'version':VERSION,'rows_imported_for_matching':c['matched_rows_in_db'],
               'strict_question_cross_cohort_candidate_pairs':strict,
               'loose_concept_cross_cohort_review_pairs':loose,
               'warning':'All matches metadata-only; study waves are not independent; comparisons are not clinical validation. Existing correlations NOT rescored.'}
        (out/'v8_replication_summary.json').write_text(json.dumps(total,indent=2))
        print('[replicate]',json.dumps(total,indent=2),flush=True)
    finally:
        con.close()
        if not keep_db:db.unlink(missing_ok=True)

def cli():
    p=argparse.ArgumentParser(description='Measurement quality control and candidate pair filtering: does not truncate to top-k or read respondent rows.')
    p.add_argument("--extra-reports", action="store_true", help="Write additional review tables.")
    p.add_argument('--discovery-dir','--v7',dest='discovery_dir',type=Path,default=Path('results/association_discovery'))
    p.add_argument('--out',type=Path,default=Path('results/measurement_quality_control'))
    p.add_argument('--stage',choices=['audit','filter','replicate','all'],default='all')
    p.add_argument('--chunk',type=int,default=50_000)
    p.add_argument('--resume',action='store_true',help='Resume filtering completed files when input sizes and modification timestamps match.')
    p.add_argument('--keep-db',action='store_true')
    args=p.parse_args()
    if args.chunk<100: p.error('chunk must be >=100')
    if not args.discovery_dir.is_dir():p.error('v7 folder not found: '+str(args.discovery_dir))
    args.out.mkdir(parents=True,exist_ok=True)
    if args.stage in ('audit','all'):metadata_table(args.discovery_dir, args.out, args.extra_reports)
    if args.stage in ('filter','all'):pair_filter(args.discovery_dir,args.out,args.chunk,resume=args.resume)
    if args.stage == 'replicate' or (args.stage == 'all' and args.extra_reports):
        replicate(args.discovery_dir,args.out,args.chunk,args.keep_db)

if __name__=='__main__':cli()
