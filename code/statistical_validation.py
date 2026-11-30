#!/usr/bin/env python3
"""Estimate uncertainty and compare correlations in independent MIDUS cohorts."""
from __future__ import annotations
import argparse
import json
import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm

V="10.0.0"
REQUIRED=['file','source','study_id','cohort_group','instrument','analysis',
          'feature_a','feature_b','v9_concept_a','v9_concept_b',
          'v9_measure_family_a','v9_measure_family_b','v9_recall_a','v9_recall_b',
          'r','n_observations','p_value','q_fdr_within_file',
          'v9_scoring_or_collision_warning','v9_both_mapping_approved',
          'v9_potential_same_concept']
ORIGINAL_WAVE_ORDER={
 'ICPSR_02760':10, 'ICPSR_04652':20, 'ICPSR_25281':30,
 'ICPSR_26841':31, # MIDUS II diary, ahead of MIDUS III diary
 'ICPSR_29282':40, 'ICPSR_36346':50, 'ICPSR_38529':60,
 'ICPSR_38837':70
}

def savejson(path, obj):
    def clean(x):
        if isinstance(x,np.generic):return x.item()
        if isinstance(x,Path):return str(x)
        raise TypeError(f'Not serializable: {type(x)}')
    Path(path).write_text(json.dumps(obj,indent=2,default=clean)+'\n')

def bh(p):
    """Benjamini-Hochberg q-values for all finite input p (including ties)."""
    a=np.asarray(p,dtype='float64')
    out=np.full(a.shape,np.nan)
    valid=np.isfinite(a)&(a>=0)&(a<=1)
    if not valid.any(): return out
    v=a[valid]
    order=np.argsort(v,kind='stable')
    vals=v[order]
    n=len(vals)
    q=np.minimum.accumulate(np.minimum(1., vals*n/np.arange(1,n+1,dtype=float))[::-1])[::-1]
    restored=np.empty(n,dtype=float);restored[order]=q
    out[valid]=restored
    return out

def approximated_ci(r,n,zvalue=1.959963984540054):
    """Fisher-z transformed CI; approximate for Pearson, not for clustered diaries."""
    rr=np.asarray(r,dtype=float); nn=np.asarray(n,dtype=float)
    lo=np.full(rr.shape,np.nan);hi=lo.copy()
    ok=np.isfinite(rr)&np.isfinite(nn)&(nn>3)&(np.abs(rr)<1)
    if ok.any():
        z=np.arctanh(rr[ok]); d=zvalue/np.sqrt(nn[ok]-3)
        lo[ok]=np.tanh(z-d);hi[ok]=np.tanh(z+d)
    # Perfect correlations are not treated as having zero uncertainty.
    return lo,hi

def load_qc(p):
    p=Path(p)
    if not p.is_file():raise FileNotFoundError(p)
    d=pd.read_csv(p,low_memory=False)
    absent=set(REQUIRED)-set(d)
    if absent:raise ValueError(f'Missing v9 pair columns: {sorted(absent)}')
    for c in ['r','n_observations','p_value','q_fdr_within_file']:
        d[c]=pd.to_numeric(d[c],errors='coerce')
    for c in ['v9_scoring_or_collision_warning','v9_both_mapping_approved','v9_potential_same_concept']:
        d[c]=d[c].astype(str).str.lower().isin(['true','1','yes'])
    return d

def get_full_fdr(discovery_dir, p_to_lookup, chunk_size=180000):
    """BH over *all* v7 between-person p-values; returns q for v9 subset.

    Only p-values are read. In-memory sorting of approximately 27.5m numbers
    requires ~500 MB+ RAM, appropriate for a Trillium batch node.
    """
    paths=sorted((discovery_dir/'pairs').glob('*_between.csv.gz'))
    if not paths:raise FileNotFoundError(f'No between pair files under {discovery_dir}/pairs')
    expected=None
    summpath=discovery_dir/'screen_summary.json'
    if summpath.is_file():
        ss=json.loads(summpath.read_text())
        expected=ss.get('analyzed') or ss.get('files_with_a_coverage_record')
        if expected is not None and len(paths)!=int(expected):
            raise RuntimeError(f'Incomplete v7 pair directory: found {len(paths)} between files, expected {expected}')
    items=[]; file_counts={}
    for k,p in enumerate(paths,1):
        count=0
        for chunk in pd.read_csv(p,usecols=['p_value'],chunksize=chunk_size):
            x=pd.to_numeric(chunk['p_value'],errors='coerce').to_numpy(dtype='float64')
            good=np.isfinite(x)&(x>=0)&(x<=1)
            if good.any():items.append(x[good]);count+=int(good.sum())
        file_counts[p.name]=count
        print(f'[full BH {k}/{len(paths)}] {p.name} | {count:,} finite p-values',flush=True)
    if not items:raise ValueError('No valid p-values in v7 between-person files')
    ps=np.concatenate(items);del items
    ps.sort(kind='quicksort')
    total=len(ps)
    # Missing/nonfinite p-values conservatively count as p=1 tests when the
    # total-test denominator is known from a completed v7 screen.
    m=max(total,int(ss.get('total_between_pairs',total))) if summpath.is_file() else total
    q_sorted=np.minimum.accumulate(np.minimum(1.,ps*(m/np.arange(1,total+1,dtype='float64')))[::-1])[::-1]
    vals=np.asarray(p_to_lookup,dtype='float64')
    out=np.full(len(vals),np.nan)
    valid=np.isfinite(vals)&(vals>=0)&(vals<=1)
    # Search exact v9 p-value in sorted v7 p-values; csv float round-trip can
    # differ slightly, but searchsorted yields the equivalent conservative tail.
    idx=np.searchsorted(ps, vals[valid],side='left')
    idx=np.minimum(idx,total-1)
    matched=np.isclose(ps[idx],vals[valid],rtol=1e-10,atol=0)
    nearest=q_sorted[idx].copy()
    nearest[~matched]=np.nan
    out[valid]=nearest
    return out,{'n_v7_between_pvalues_finite':int(total),'n_v7_tests_in_fdr_family':int(m),
                'candidate_p_values_not_located_in_original_v7':int((~matched).sum()),'v7_files_scanned':len(paths),
                'per_file_valid_p_counts':file_counts}

def annotate_candidate(d,full_fdr, discovery_dir, chunksize):
    d=d.copy()
    between=(d.analysis=='between_person').to_numpy()
    n=d.n_observations.to_numpy(float);r=d.r.to_numpy(float)
    valid=between&np.isfinite(r)&(np.abs(r)<=1)&np.isfinite(n)&(n>3)
    d['v10_approx_95ci_low']=np.nan;d['v10_approx_95ci_high']=np.nan
    lo,hi=approximated_ci(r[valid],n[valid])
    d.loc[valid,'v10_approx_95ci_low']=lo
    d.loc[valid,'v10_approx_95ci_high']=hi
    d['v10_ci_method']=np.where(valid,'fisher_z_approx_between_person','not_applicable_descriptive_or_invalid')
    target=d.p_value.to_numpy(float).copy()
    target[~between]=np.nan
    d['v10_q_bh_among_v9_between_candidate_records']=bh(target)
    full_info={}
    if full_fdr:
        q,full_info=get_full_fdr(discovery_dir,target,chunksize)
        d['v10_q_bh_among_ALL_v7_between_tests']=q
    else:
        d['v10_q_bh_among_ALL_v7_between_tests']=np.nan
    # A Bonferroni bound can use the complete v7 denominator even when the
    # optional full-BH scan is not requested.
    summary_path=discovery_dir/'screen_summary.json'
    total=None
    if summary_path.is_file():
        try:total=int(json.loads(summary_path.read_text())['total_between_pairs'])
        except (KeyError,TypeError,ValueError):pass
    if full_info:total=full_info['n_v7_tests_in_fdr_family']
    if total and total>0:
        d['v10_p_bonferroni_all_v7_between_tests']=np.minimum(1.,target*total)
    else:d['v10_p_bonferroni_all_v7_between_tests']=np.nan
    d['v10_independent_inference_eligible']=valid
    return d, full_info, total

def attach_full_metadata_classes(d, harmonization_dir):
    """Attach FULL inventory-derived class labels, never to restrict discovery."""
    path=harmonization_dir/'harmonization_review_ALL_FEATURES.csv'
    if not path.is_file():
        d['v10_auto_class_a']='unknown_metadata_not_provided'
        d['v10_auto_class_b']='unknown_metadata_not_provided'
    else:
        m=pd.read_csv(path,usecols=['file','feature','v8_class'],low_memory=False)
        m=m.drop_duplicates(['file','feature'],keep='first')
        s=m.set_index(['file','feature'])['v8_class']
        for suffix in ['a','b']:
            ix=pd.MultiIndex.from_frame(d[['file','feature_'+suffix]])
            d['v10_auto_class_'+suffix]=s.reindex(ix).fillna('not_found_in_feature_review').to_numpy()
    direct={'direct_symptom_candidate','conditional_symptom_candidate','related_affect_measure'}
    broader=direct|{'possible_symptom_review'}
    d['v10_both_direct_class_candidates']=(d.v10_auto_class_a.isin(direct)&d.v10_auto_class_b.isin(direct))
    d['v10_both_broad_symptom_class_candidates']=(d.v10_auto_class_a.isin(broader)&d.v10_auto_class_b.isin(broader))
    return d

def make_canonical(d):
    """Sort concepts and orient their scale/recall labels to match."""
    c1=d.v9_concept_a.fillna('').astype(str).str.strip().str.lower()
    c2=d.v9_concept_b.fillna('').astype(str).str.strip().str.lower()
    flip=(c1>c2).to_numpy()
    a=c1.to_numpy();b=c2.to_numpy()
    good=(a!='')&(b!='')&(a!=b)
    d=d.copy()
    d['v10_concept_a']=np.where(flip,b,a)
    d['v10_concept_b']=np.where(flip,a,b)
    for suffix in ['measure_family','recall']:
        u=d['v9_'+suffix+'_a'].fillna('unspecified').astype(str).str.strip().str.lower().to_numpy()
        v=d['v9_'+suffix+'_b'].fillna('unspecified').astype(str).str.strip().str.lower().to_numpy()
        d['v10_'+suffix+'_a']=np.where(flip,v,u)
        d['v10_'+suffix+'_b']=np.where(flip,u,v)
    d['v10_distinct_named_concepts']=good
    # A compact string key used only for matching. Separator is intentionally
    # not stripped or normalized by fuzzy label similarity.
    d['v10_provisional_strict_key']=(d['instrument'].astype(str)+'§'+d['analysis'].astype(str)+'§'+
        d.v10_concept_a+'§'+d.v10_concept_b+'§'+d.v10_measure_family_a+'§'+
        d.v10_measure_family_b+'§'+d.v10_recall_a+'§'+d.v10_recall_b)
    return d

def evaluate_independent(d, min_n, margin):
    """Retains all eligible aligned concept pairs, with one prespecified context
    per independent cohort (NOT best p/r). Ambiguity is reported, not hidden."""
    d=d[(d.v10_distinct_named_concepts)&
        d.cohort_group.isin(['MIDUS_ORIGINAL','MIDUS_REF','SWAN']) &
        d.r.notna() & d.n_observations.notna()].copy()
    d['v10_study_priority']=d.study_id.map(ORIGINAL_WAVE_ORDER).fillna(900).astype(int)
    # Count all matching measurement candidates within a physical file.
    grp=['v10_provisional_strict_key','cohort_group','file']
    d['v10_same_concept_pair_options_in_file']=d.groupby(grp,sort=False)['r'].transform('size')
    d['v10_distinct_files_available_for_cohort']=d.groupby(['v10_provisional_strict_key','cohort_group'],sort=False)['file'].transform('nunique')
    # Deterministic, independent of correlation strength, sign or significance:
    # first originally enrolled wave, then largest eligible sample, then file/name.
    d=d.sort_values(['v10_provisional_strict_key','cohort_group','v10_study_priority',
                     'n_observations','file','feature_a','feature_b'],
                    ascending=[True,True,True,False,True,True,True],kind='mergesort')
    choose=d.drop_duplicates(['v10_provisional_strict_key','cohort_group'],keep='first')
    originals=choose[choose.cohort_group=='MIDUS_ORIGINAL'].set_index('v10_provisional_strict_key')
    refs=choose[choose.cohort_group=='MIDUS_REF'].set_index('v10_provisional_strict_key')
    shared=originals.index.intersection(refs.index)
    out=pd.DataFrame(index=shared)
    out.index.name='match_key'
    for prefix,frame in [('original',originals),('refresher',refs)]:
        for col in ['file','study_id','instrument','analysis','feature_a','feature_b',
                    'v10_concept_a','v10_concept_b','v10_measure_family_a','v10_measure_family_b',
                    'v10_recall_a','v10_recall_b','r','n_observations','p_value','q_fdr_within_file',
                    'v10_q_bh_among_v9_between_candidate_records',
                    'v10_q_bh_among_ALL_v7_between_tests','v10_p_bonferroni_all_v7_between_tests',
                    'v10_same_concept_pair_options_in_file','v10_distinct_files_available_for_cohort',
                    'v9_scoring_or_collision_warning','v9_both_mapping_approved',
                    'v10_auto_class_a','v10_auto_class_b','v10_both_direct_class_candidates',
                    'v10_both_broad_symptom_class_candidates']:
            out[prefix+'_'+col]=frame.loc[shared,col].to_numpy()
    out=out.reset_index().rename(columns={'index':'match_key'})
    sw=choose[choose.cohort_group=='SWAN'].set_index('v10_provisional_strict_key')
    swidx=sw.index.intersection(shared)
    out['swan_matching_context_available']=out.match_key.isin(swidx)
    out['swan_r_exploratory']=out.match_key.map(sw.r)
    out['swan_study_id']=out.match_key.map(sw.study_id)
    out['swan_n_observations']=out.match_key.map(sw.n_observations)
    x=out.original_r.to_numpy(float);y=out.refresher_r.to_numpy(float)
    n1=out.original_n_observations.to_numpy(float);n2=out.refresher_n_observations.to_numpy(float)
    valid=(out.original_analysis.eq('between_person').to_numpy() &
           out.refresher_analysis.eq('between_person').to_numpy() &
           np.isfinite(x)&np.isfinite(y)&(np.abs(x)<1)&(np.abs(y)<1)&
           (n1>=min_n)&(n2>=min_n)&(n1>3)&(n2>3))
    out['v10_valid_independent_between_person_comparison']=valid
    out['same_sign']=np.sign(x)==np.sign(y)
    out['r_difference_ref_minus_original']=y-x
    out['abs_r_difference']=np.abs(y-x)
    # Independent cohort correlation comparison, approximate Fisher z.
    zstat=np.full(len(out),np.nan); pdiff=zstat.copy(); drse=zstat.copy()
    ci95lo=zstat.copy();ci95hi=zstat.copy();ci90lo=zstat.copy();ci90hi=zstat.copy()
    origlo=zstat.copy();orighi=zstat.copy(); reflo=zstat.copy();refhi=zstat.copy()
    if valid.any():
        x0=x[valid];y0=y[valid];a=n1[valid];b=n2[valid]
        se=np.sqrt(1/(a-3)+1/(b-3))
        zstat[valid]=(np.arctanh(y0)-np.arctanh(x0))/se
        pdiff[valid]=2*norm.sf(np.abs(zstat[valid]))
        # Delta method for correlation difference; does not assert equality
        # merely because Fisher difference is nonsignificant.
        drse[valid]=np.sqrt(((1-x0*x0)**2)/(a-3)+((1-y0*y0)**2)/(b-3))
        delta=y0-x0
        ci95lo[valid]=delta-1.95996398454*drse[valid]
        ci95hi[valid]=delta+1.95996398454*drse[valid]
        ci90lo[valid]=delta-1.64485362695*drse[valid]
        ci90hi[valid]=delta+1.64485362695*drse[valid]
        origlo[valid],orighi[valid]=approximated_ci(x0,a)
        reflo[valid],refhi[valid]=approximated_ci(y0,b)
    for name,arr in [('fisher_z_difference_statistic',zstat),('p_difference_two_sided',pdiff),
                     ('se_r_difference_delta_method',drse),
                     ('r_difference_95ci_low',ci95lo),('r_difference_95ci_high',ci95hi),
                     ('r_difference_90ci_low',ci90lo),('r_difference_90ci_high',ci90hi),
                     ('original_r_95ci_low',origlo),('original_r_95ci_high',orighi),
                     ('refresher_r_95ci_low',reflo),('refresher_r_95ci_high',refhi)]:out[name]=arr
    out['q_bh_difference_within_ALL_independent_comparisons']=bh(pdiff)
    for cohort in ['original','refresher']:
        c=cohort+'_p_value'
        p=out[c].to_numpy(float).copy()
        p[~valid]=np.nan
        out['q_bh_'+cohort+'_within_ALL_independent_comparisons']=bh(p)
    out['v10_fdr_significant_in_both_cohorts']=(
        (out.q_bh_original_within_ALL_independent_comparisons<.05)&
        (out.q_bh_refresher_within_ALL_independent_comparisons<.05))
    out['v10_fdr_significant_in_both_cohorts_and_same_direction']=(out.v10_fdr_significant_in_both_cohorts & out.same_sign)
    out['v10_equivalent_within_exploratory_r_margin']=valid & (ci90lo>-margin)&(ci90hi<margin)
    out['v10_no_automatic_scoring_warning']=(~out.original_v9_scoring_or_collision_warning.astype(bool)) & (~out.refresher_v9_scoring_or_collision_warning.astype(bool))
    out['v10_unambiguous_within_selected_file']=(out.original_v10_same_concept_pair_options_in_file==1)&(out.refresher_v10_same_concept_pair_options_in_file==1)
    out['v10_verified_both_cohorts']=(out.original_v9_both_mapping_approved.astype(bool)&out.refresher_v9_both_mapping_approved.astype(bool))
    out['v10_unspecified_recall_or_family']=(out.original_v10_recall_a.eq('unspecified')|
       out.original_v10_recall_b.eq('unspecified')|out.original_v10_measure_family_a.eq('unspecified')|
       out.original_v10_measure_family_b.eq('unspecified'))
    out['v10_provisional_replication_signal']=(
        out.v10_fdr_significant_in_both_cohorts_and_same_direction &
        out.v10_no_automatic_scoring_warning & out.v10_unambiguous_within_selected_file)
    out['v10_effect_at_least_0p20_both']=(np.abs(x)>=0.2)&(np.abs(y)>=0.2)
    out['v10_both_direct_class_candidates_all_cohorts']=(
        out.original_v10_both_direct_class_candidates.astype(bool)&
        out.refresher_v10_both_direct_class_candidates.astype(bool))
    out['v10_broad_symptom_class_candidates_all_cohorts']=(
        out.original_v10_both_broad_symptom_class_candidates.astype(bool)&
        out.refresher_v10_both_broad_symptom_class_candidates.astype(bool))
    out['v10_clinically_validated']=False # Does NOT infer approval from lexical overlap
    return out, {'candidate_keys_with_any_two_independent_cohorts':int(len(out)),
        'valid_independent_between_person_pairs':int(valid.sum()),
        'signals_both_cohorts_fdr_and_same_sign':int(out.v10_fdr_significant_in_both_cohorts_and_same_direction.sum()),
        'provisional_signals_after_automatic_qc':int(out.v10_provisional_replication_signal.sum()),
        'metadata_approved_pairs_both_cohorts':int(out.v10_verified_both_cohorts.sum()),
        'both_direct_class_candidates_all_cohorts':int(out.v10_both_direct_class_candidates_all_cohorts.sum()),
        'broad_symptom_class_candidates_all_cohorts':int(out.v10_broad_symptom_class_candidates_all_cohorts.sum()),
        'with_swan_strict_matching_context':int(out.swan_matching_context_available.sum()),
        'n_replicated_pairs_with_at_least_one_multiple_question_context':int((~out.v10_unambiguous_within_selected_file).sum()),
        'n_within_or_other_not_given_independent_fisher_tests':int((~valid).sum())}

def review_related(related,outdir):
    if related.is_file():
        r=pd.read_csv(related,low_memory=False)
        # This is not inferential replication: different scales/recalls are not
        # declared interchangeable just because the concept labels look alike.
        r['v10_validation_status']='RELATED_MEASURES_REQUIRE_CODEBOOK_HARMONIZATION_NO_INFERENTIAL_COMBINATION'
        r.to_csv(outdir/'v10_related_measurements_ALL_FOR_REVIEW.csv.gz',compression={'method':'gzip','compresslevel':1},index=False)
        return int(len(r))
    return None

def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--extra-reports", action="store_true", help="Write additional review tables.")
    ap.add_argument('--harmonization-dir','--v9',dest='harmonization_dir',type=Path,default=Path('results/cross_cohort_harmonization'))
    ap.add_argument('--discovery-dir','--v7',dest='discovery_dir',type=Path,default=Path('results/association_discovery'))
    ap.add_argument('--out',type=Path,default=Path('results/statistical_validation'))
    ap.add_argument('--full-fdr',action='store_true',help='Compute BH over all v7 between-person tests (reads compressed pair files)')
    ap.add_argument('--min-n',type=int,default=80)
    ap.add_argument('--equivalence-margin',type=float,default=0.10,help='Exploratory TOST margin in correlation points, not clinically validated')
    ap.add_argument('--chunk',type=int,default=180000)
    args=ap.parse_args()
    if not (0<args.equivalence_margin<1):ap.error('equivalence margin must be between 0 and 1')
    args.out.mkdir(parents=True,exist_ok=True)
    qfile=args.harmonization_dir/'v9_all_candidate_pair_QC.csv.gz'
    if not qfile.is_file():raise FileNotFoundError(f'Expected v9 file: {qfile}')
    print('[load] v9 full candidate catalog',flush=True)
    d=load_qc(qfile)
    d=attach_full_metadata_classes(d,args.harmonization_dir)
    d,global_info,denom=annotate_candidate(d,args.full_fdr,args.discovery_dir,args.chunk)
    between=d.analysis.eq('between_person')
    d['v10_statistical_status'] = np.where(
        between, 'BETWEEN_PERSON',
        'DESCRIPTIVE_WITHIN_PERSON_CLUSTERED_UNCERTAINTY_NOT_AVAILABLE_FROM_AGGREGATES')
    if args.extra_reports and (~between).any():
        d.loc[~between].to_csv(
            args.out/'v10_within_person_descriptive_NO_NAIVE_PVALUES.csv.gz',
            index=False, compression={'method':'gzip','compresslevel':1})
    print('[write] full catalog with per-correlation uncertainty',flush=True)
    d.to_csv(args.out/'v10_all_candidate_statistical_audit.csv.gz',compression={'method':'gzip','compresslevel':1},index=False)
    d=d[[
      'file','source','study_id','cohort_group','instrument','analysis','feature_a','feature_b',
      'v9_concept_a','v9_concept_b','v9_measure_family_a','v9_measure_family_b',
      'v9_recall_a','v9_recall_b','r','n_observations','p_value','q_fdr_within_file',
      'v9_scoring_or_collision_warning','v9_both_mapping_approved',
      'v10_auto_class_a','v10_auto_class_b','v10_both_direct_class_candidates','v10_both_broad_symptom_class_candidates',
      'v10_q_bh_among_v9_between_candidate_records','v10_q_bh_among_ALL_v7_between_tests',
      'v10_p_bonferroni_all_v7_between_tests'
    ]].copy()
    d=make_canonical(d)
    print('[compare] independent original versus Refresher, all aligned pairs',flush=True)
    independent,summary=evaluate_independent(d,args.min_n,args.equivalence_margin)
    independent.to_csv(args.out/'v10_independent_original_vs_refresher_ALL.csv.gz',index=False,compression={'method':'gzip','compresslevel':1})
    print('[write] full related-measurement review',flush=True)
    nrelated=review_related(args.harmonization_dir/'v9_related_measurement_review_cross_cohort_candidates.csv.gz',args.out)
    # Keep every potential SWAN/MIDUS match without treating differently
    # named questions as equivalent. Strict SWAN matches are in the main table.
    if args.extra_reports:
        swan_table=independent[independent.swan_matching_context_available].copy()
        swan_table.to_csv(args.out/'v10_swan_midus_strict_overlap_DESCRIPTIVE.csv',index=False)
    if args.extra_reports and (args.harmonization_dir/'cross_source_question_SUGGESTIONS.csv.gz').is_file():
        sugg=pd.read_csv(args.harmonization_dir/'cross_source_question_SUGGESTIONS.csv.gz')
        sugg['v10_status']='UNVERIFIED_LEXICAL_SUGGESTION_NOT_A_HARMONIZED_MEASURE'
        sugg.to_csv(args.out/'v10_swan_midus_mapping_suggestions_FOR_CODEBOOK_REVIEW.csv',index=False)
    if args.extra_reports and (args.discovery_dir/'swan_longitudinal_summary.json').is_file():
        long=json.loads((args.discovery_dir/'swan_longitudinal_summary.json').read_text())
        savejson(args.out/'v10_swan_longitudinal_status_DESCRIPTIVE_ONLY.json',
            {'v7_longitudinal_summary':long,'inferential_status':'Participant-cluster uncertainty NOT inferable from aggregate r; original visits overlap; no p-values asserted.'})
    counts={
        'version':V,'v9_input_candidate_records':int(len(d)),
        'between_person_records':int(between.sum()),
        'within_person_descriptive_records':int((~between).sum()),
        'v9_candidate_family_fdr_test_count':int(np.isfinite(d.loc[between,'p_value']).sum()),
        'v7_global_family_tests_for_bonferroni':int(denom) if denom else None,
        'exact_full_v7_bh_requested':bool(args.full_fdr),
        'full_v7_fdr_scan':global_info,'independent_cohort_comparisons':summary,
        'related_measurement_review_groups':nrelated,
        'equivalence_margin_r':args.equivalence_margin,
        'min_n_independent_comparison':args.min_n,
        'critical_limitations':[
          'All concepts and scales remain provisionally matched unless explicitly codebook approved. Lexical matches are not validation.',
          'Many candidate variables are contextual or derived measures, not clinical symptoms; preserve class/QC flags.',
          'Correlation, CI and Fisher tests rely on independent participants, approximate Pearson model and valid coding.',
          'One context per cohort is selected by fixed study priority and sample size, not by coefficient or p-value; other contexts not pooled.',
          'The BH family of candidate associations (v9) is selected out of the 27m original tests. Interpret global v7 BH and Bonferroni separately.',
          'BH across exploratory replicated matches may not fully control FDR under all dependency structures.',
          'Within-person diary and SWAN longitudinal aggregates do not support valid participant-clustered p-values.',
          'Nonsignificant Fisher difference does NOT prove effect equivalence; the 90% CI within chosen margin is an exploratory TOST criterion.',
          'Do not export restricted MIDUS participant records or assume commercial-use permission.'
        ]}
    savejson(args.out/'v10_statistical_validation_summary.json',counts)
    print(json.dumps({k:v for k,v in counts.items() if k not in ('critical_limitations','full_v7_fdr_scan')},indent=2),flush=True)
    print('[done]',args.out,flush=True)

if __name__=='__main__':main()
