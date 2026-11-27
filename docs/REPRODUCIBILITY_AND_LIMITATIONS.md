# Reproducibility, QC and interpretation

This code is a research **discovery and auditing workflow**. It is not a clinically validated symptom ontology, causal-effect estimator, diagnostic tool, or independent longitudinal inference engine.

## Analysis scope

1. Inventory every accessible Stata variable in SWAN and MIDUS study files.
2. V7.2 screens eligible, nonadministrative measurable fields across all physical datasets (not a handpicked subset), computes between-person correlations, descriptive person-centered daily correlations where participant identifiers permit, and descriptive consecutive-wave SWAN changes.
3. V8 classifies questionnaire measurements provisionally and audits scoring and label-collision risks; it does not edit original correlations.
4. V9 prepares complete codebook review tables and provisional concept/scale/recall harmonization. V9 also has an *optional* carefully gated rescore path requiring manual codebook approval and access to the original authorized Stata files. This repository contains the **corrected NumPy JSON serializer** that resolves an earlier v9 `int64 is not JSON serializable` crash.
5. V10 computes approximate Fisher-z confidence intervals, complete-v7-family BH FDR if `--full-fdr` is used, independent-cohort (MIDUS Original vs Refresher) comparisons and exploratory effect equivalence checks.

## Interpretive guardrails

- Positive, negative and nonsignificant eligible associations are retained. The main discovery does not impose a top-k or handpicked symptom list.
- Pearson correlations for scored ordinal/categorical questions depend on response coding. Missing codes, skip patterns and direction must be verified against original codebooks before conclusions.
- Semantic matching is **not** measurement equivalence; matching by normalized label, scale family or recall window is *provisional* until manually checked.
- MIDUS Original waves can include overlapping participants. V10 picks one prespecified original context per proposed comparison and separately evaluates Refresher rather than pooling dependent waves.
- Direction agreement does not prove replication; an insignificant cohort difference does not establish equivalence. The ±0.10 equivalence margin is exploratory, not a validated threshold.
- Per-file BH and complete-v7 BH belong to different hypothesis families. V10 also reports within-selected-candidate-family tests; interpret these as exploratory.
- The complete-v7 FDR scan in the referenced run had **3,486 candidate p-values not located in the original v7 files**. Inspect these records before treating all BH assignments as reconciled.
- Person-centered diary and SWAN longitudinal correlations are **descriptive**. Repeated observations of the same person cannot be given naive independent-observation confidence intervals/p-values from these aggregates. Cluster-robust or mixed-model inference would require participant-level data and verified longitudinal measurements.
- All automatic classifications and mappings are unverified. The referenced run applied zero manually codebook-approved overrides.

## Data governance

No SWAN/MIDUS participant-level data or study distributions are bundled. Store authorized `.dta` files under `data/` *locally* or in an approved compute environment. `data/`, `results/`, raw Stata files and common large exports are ignored by Git. Review the terms of each source study (including MIDUS research/noncommercial restrictions) before access, use, republishing questionnaire content, or commercial use. These rules are independent of GitHub privacy settings.

## Historical result counts (illustrative, not repository fixtures)

User-run v10 summary from November 2026:

- 34 original v7 dataset pair files, 27,457,879 between-person tests, 914,847 v9 candidate records.
- 74,840 independent-cohort between-person candidate comparisons; 17,463 same-direction matches with both-cohort FDR flags; 6,041 exploratory QC-filtered signals.
- 105,379 descriptive SWAN consecutive-transition correlations and 229,180 descriptive within-person diary correlations in v7.
- The historical figures depend on the exact input datasets, codebook decisions and options. They should **not** be presented as newly reproduced by a fresh clone.
