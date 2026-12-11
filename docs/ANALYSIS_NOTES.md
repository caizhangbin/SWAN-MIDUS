# Analysis notes

## Measurement screening and review

Discovery evaluates every eligible nonadministrative numeric field. Nominal variables may be represented by separate binary features, while ordered and numeric variables retain their scored values. The variable and feature audits record the scoring rules, exclusions and possible missing-value codes. Check questionable codes and feature collisions against the source questionnaires before rescoring.

Harmonization uses concept, measurement family and recall period. Review tables retain automatic matches and manual decisions separately. Changes to response codes or scoring direction require rerunning correlations; changes to mappings alone do not.

## Statistical comparisons

MIDUS Original waves can share participants. The independent comparison uses one Original context selected by study priority and sample size, and one Refresher context. SWAN overlaps are reported separately.

Within-file and full-screen BH corrections cover different test families. The selected candidate family has its own correction. The full-screen linkage reports unmatched p-values in the validation summary; inspect them before using the corresponding adjusted values. A historical run reported 3,486 unmatched candidate p-values.

Person-centered diary correlations and consecutive-visit SWAN changes are descriptive. Participant-level models or clustered uncertainty estimates would be needed for repeated-observation inference. For between-person correlations, effect equivalence uses the chosen correlation margin and a 90% confidence interval, rather than a nonsignificant difference test alone.

## Predictive modelling

Random forest and elastic net use the same participant-disjoint holdout split (25% test, seed 42 by default). The scripts exclude sibling encodings and matching question/concept labels from the predictor set, fit preprocessing on training rows and weight repeated observations by participant. They report balanced accuracy, AUC and macro F1 for binary targets; R² and MAE for regression targets. Baseline metrics, sample counts and model status are included in the performance tables.

Random forest ranks predictors by impurity importance; elastic net ranks them by absolute coefficient magnitude. Both estimate permutation importance for the highest-ranked predictors on the test set. Elastic net also reports the number of nonzero coefficients and convergence status. The current models use same-file measurements; a future longitudinal prediction analysis should enforce predictor measurement before outcome measurement. For tuning, use participant-grouped validation within the training set and reserve the test set for final evaluation.

## Next steps

Review matching and scoring decisions, compare model performance against baselines, test stability across cohorts, and explore lagged prediction using confirmed longitudinal measurements. Check the source study agreements before sharing data or derived exports.
