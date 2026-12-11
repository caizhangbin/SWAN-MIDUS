# SWAN–MIDUS analysis

This project explores associations across the Study of Women's Health Across the Nation (SWAN) and Midlife in the United States (MIDUS) datasets. It includes full-inventory association screening, longitudinal analysis, measurement QC, cross-cohort comparisons and predictive modelling.

Each analysis is run separately. If the required intermediate results already exist, there is no need to rerun earlier steps.

## Setup on Azure

Use an Azure compute instance with Python 3.11, sufficient RAM and disk space, and access to the study files. Open a terminal in the project directory and create a virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Place the Stata files under `data/MIDUS/` and `data/SWAN/`. Keep the original `ICPSR_XXXXX` study folders and `DSXXXX` sections. If the files are stored on Azure-mounted storage, pass the local mount path to `--root` (or `--data` for harmonization rescoring).

```text
SWAN-MIDUS/
  code/
  docs/
  scripts/
  tests/
  data/
    MIDUS/
    SWAN/
  results/
```

The raw data and generated results are not included. Keep both outside Git and use storage permitted by the source data agreements.

## 1. Dataset inventory

Collects variable names, question labels and response codes from the Stata files.

```bash
python code/dataset_inventory.py --root data --out results/cross_dataset_inventory
```

Check `dataset_files.csv` and `inventory_summary.json` for missing or unreadable files. `all_variables.csv` is the input to the discovery stage.

## 2. Association discovery (v7.2)

Screens all eligible measurements and calculates pairwise correlations within each dataset, person-centered diary correlations and consecutive-visit changes in SWAN. Positive, negative and nonsignificant associations are retained.

```bash
python code/association_discovery.py \
  --stage all --root data \
  --inventory results/cross_dataset_inventory/all_variables.csv \
  --out results/association_discovery \
  --scope all-measurable --min-n 80 --block 80 --threads 4
```

Adjust `--threads` to the Azure instance. Use `--resume` with the same input and options to continue interrupted screening. The older `--triage` input is optional. `--stage prepare`, `--stage screen` and `--stage swan-longitudinal` can be run separately.

Main outputs: `full_variable_audit.csv`, `feature_eligibility_audit.csv`, `field_scoring_audit.csv`, `file_coverage.csv`, `screen_summary.json` and the compressed files under `pairs/`.

## 3. Measurement quality control (v8)

Classifies measurements, identifies possible scoring problems and duplicate feature definitions, and extracts symptom-candidate pairs from the full screening results.

```bash
python code/measurement_quality_control.py \
  --stage all --discovery-dir results/association_discovery \
  --out results/measurement_quality_control --chunk 50000
```

Use `--resume` to reuse completed filtering files if the inputs are unchanged. The audit and filtering steps can also be run separately with `--stage audit` or `--stage filter`.

Main outputs: `full_variable_review_v8.csv`, `feature_review_v8.csv`, `candidate_pairs/`, `v8_audit_summary.json` and `v8_filter_summary.json`.

## 4. Cross-cohort harmonization (v9)

Matches measurements by concept, scoring family and recall period, and creates review tables for SWAN and MIDUS comparisons.

```bash
python code/cross_cohort_harmonization.py \
  --stage all --discovery-dir results/association_discovery \
  --qc-dir results/measurement_quality_control \
  --out results/cross_cohort_harmonization \
  --chunk 50000 --suggestion-min-similarity 0.70
```

Main outputs: `v9_all_candidate_pair_QC.csv.gz`, `v9_scale_recall_aligned_cross_cohort_candidates.csv.gz`, `scoring_review_ALL_VARIABLES.csv`, `harmonization_review_ALL_FEATURES.csv` and `cross_source_question_SUGGESTIONS.csv.gz`.

To apply mapping decisions, edit the harmonization review table, then rerun `--stage harmonize` with `--harmonization-review PATH`. Scoring changes require a separate `--stage rescore` run with the reviewed scoring table (`--scoring-review PATH`) and original data (`--data PATH`). This creates a `corrected_v7/` overlay; use it as the discovery input when rerunning QC, harmonization and validation in new output directories.

## 5. Statistical validation (v10)

Calculates confidence intervals, multiple-testing corrections, MIDUS Original versus Refresher comparisons and effect-equivalence tests.

```bash
python code/statistical_validation.py \
  --discovery-dir results/association_discovery \
  --harmonization-dir results/cross_cohort_harmonization \
  --out results/statistical_validation \
  --min-n 80 --equivalence-margin 0.10 --full-fdr
```

`--full-fdr` reads the original between-person pair files to calculate BH-adjusted values across the full screening family. This step can require substantial memory.

Main outputs:

- `v10_all_candidate_statistical_audit.csv.gz`
- `v10_independent_original_vs_refresher_ALL.csv.gz`
- `v10_related_measurements_ALL_FOR_REVIEW.csv.gz` (when available)
- `v10_statistical_validation_summary.json`

## 6. Random forest

Uses the original data and the discovery variable audit. It does not depend on steps 3–5. Each eligible target is modelled using other measurements in the same dataset, with participants separated between training and test sets.

```bash
python code/swan_midus_random_forest.py \
  --root data --audit results/association_discovery/full_variable_audit.csv \
  --out results/random_forest --scope all-measurable \
  --min-n 80 --trees 200 --threads 8
```

Outputs: `rf_model_performance.csv.gz`, `rf_predictor_importance.csv.gz` and `rf_summary.json`.

## 7. Elastic net

Uses the same data preparation and participant split as random forest. Binary targets use elastic-net logistic regression; numeric and ordered targets use elastic-net regression. Predictors are imputed and standardized using the training set.

```bash
python code/swan_midus_elastic_net.py \
  --root data --audit results/association_discovery/full_variable_audit.csv \
  --out results/elastic_net --scope all-measurable \
  --min-n 80 --alpha 0.1 --C 1.0 --l1-ratio 0.5
```

Outputs: `en_model_performance.csv.gz`, `en_predictor_importance.csv.gz` and `en_summary.json`. The coefficients are on the standardized predictor scale. Regularization settings are fixed by default; tuning them with grouped cross-validation is a separate analysis.

Both modelling scripts use a SQLite checkpoint. Rerun the same command to continue; use a new output directory after changing the data, scoring code, model code or settings. The models use measurements from the same file, not necessarily from earlier visits.

## Checking and reusing results

Check the core analysis summaries:

```bash
python scripts/verify_run.py
```

Check an individual analysis:

```bash
python scripts/verify_run.py --stage random_forest --stage elastic_net
```

The optional `--extra-reports` flag on the discovery, QC, harmonization and statistical validation scripts writes additional review tables. Discovery and QC also have older cross-cohort comparison steps (`--stage compare` and `--stage replicate`). Neither is required for steps 4–5.

For older results directories named `full_discovery_v7_1`, `full_discovery_v8`, `full_discovery_v9` or `full_discovery_v10`, pass the actual directory paths with the relevant command-line options. The v8–v10 filenames and analytical columns are largely unchanged; the redundant `v10_clinically_validated` column and narrative summary fields have been removed.

See [analysis notes](docs/ANALYSIS_NOTES.md) for details on scoring, FDR, repeated observations and model evaluation.
