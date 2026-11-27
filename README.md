# SWAN–MIDUS full-inventory symptom association discovery

Python scripts for screening SWAN and MIDUS measurements, harmonizing candidate associations and comparing independent cohorts (v7.2–v10).

The pipeline retains the complete screened measurement inventory and all eligible positive/negative/nonsignificant pairwise results, rather than a manually limited symptom shortlist. Automatically identified symptoms, concept matches and replicated effects are *provisional* until original questionnaires and scoring are verified.

## Pipeline

| Step | Script | Purpose |
|---|---|---|
| 0 | `code/inventory_swan_midus.py` | Inventory all Stata variables, labels and response labels, with no participant-level export |
| 1 | `code/swan_midus_full_discovery_v7_2.py` | Exhaustive eligible-measurement screening, per-file pair correlations, descriptive longitudinal change correlations |
| 2 | `code/swan_midus_full_discovery_v8.py` | QC classification and auditing of every discovered candidate pair |
| 3 | `code/swan_midus_v9_full_coverage.py` | Full-feature mapping review, provisional cross-cohort harmonization; optional codebook-approved rescoring |
| 4 | `code/swan_midus_v10_statistical_validation.py` | Confidence intervals, multiple-testing adjustments, independent MIDUS Original/Refresher comparisons |

Raw data and generated results are not included.

## Requirements

- Python **3.11** and packages in `requirements.txt`.
- Authorized SWAN and MIDUS Stata `.dta` datasets for a new v7 run. The v8–v10 stages use previously generated aggregates and can be run without raw records.
- Enough disk/RAM for tens of millions of pairwise tests (a scheduled HPC compute node is recommended for v7 and v10 `--full-fdr`).

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
```

### Input layout

Store authorized files **outside version control** under a root matching the inventory structure:

```
project/
  code/            # scripts in this repository
  data/
    MIDUS/          # institutionally authorized .dta files below here
    SWAN/           # institutionally authorized .dta files below here
  results/         # generated; ignored by Git
  slurm/
```

The inventory recognizes `ICPSR_XXXXX` study paths and `DSXXXX` section names. Inspect the `dataset_files.csv` inventory for missing or unexpectedly classified studies before screening. **Do not commit raw data, participant IDs, codebook-restricted exports, or result files by default.**

## Run from a clean copy

Commands below are run **from the repository root** in an approved environment.

**0. Inventory** all accessible measurements (no participant rows exported):

```bash
.venv/bin/python code/inventory_swan_midus.py \
  --root data --out results/cross_dataset_inventory
```

**1. V7.2: complete screening**; the prior v5 `--triage` file is *optional*: if absent, v7 uses metadata-only annotations and still screens all measurable, nonadministrative fields.

```bash
.venv/bin/python code/swan_midus_full_discovery_v7_2.py \
  --stage all --root data \
  --inventory results/cross_dataset_inventory/all_variables.csv \
  --triage results/symptom_discovery_v5/all_candidate_triage.csv \
  --out results/full_discovery_v7_1 \
  --scope all-measurable --min-n 80 --block 80 --threads 4
```

If resuming interrupted **existing** v7 screening, use the *same options and output folder* with `--resume`. Do not mix results produced with different options.

**2. V8: complete QC and candidate-classification audit:**

```bash
.venv/bin/python code/swan_midus_full_discovery_v8.py \
  --stage all --resume \
  --v7 results/full_discovery_v7_1 \
  --out results/full_discovery_v8 --chunk 50000
```

**3. V9: provisional full-feature harmonization (corrected serializer):**

```bash
.venv/bin/python code/swan_midus_v9_full_coverage.py \
  --stage all --v7 results/full_discovery_v7_1 \
  --v8 results/full_discovery_v8 \
  --out results/full_discovery_v9 \
  --chunk 50000 --suggestion-min-similarity 0.70
```

**4. V10: full statistical validation**, with BH FDR across the complete original v7 between-person family:

```bash
.venv/bin/python code/swan_midus_v10_statistical_validation.py \
  --v7 results/full_discovery_v7_1 \
  --v9 results/full_discovery_v9 \
  --out results/full_discovery_v10 \
  --min-n 80 --equivalence-margin 0.10 --full-fdr
```

**Already have v7–v9 results?** Run only v10; there is no reason to redo the full screen. A GitHub checkout is not a request to rerun raw-data analysis.

## SLURM / Trillium

The `slurm/` folder provides four **portable** batch scripts. They assume you submit from the repository root, have created `.venv`, and have already generated the needed predecessor stages. Provide your own allocation and optional mail address **at submission time** rather than committing them into a public repo:

```bash
sbatch --account=YOUR_ALLOCATION --mail-user=YOUR_EMAIL slurm/01_v7_full_discovery.sbatch
sbatch --account=YOUR_ALLOCATION --mail-user=YOUR_EMAIL slurm/02_v8_quality_audit.sbatch
sbatch --account=YOUR_ALLOCATION --mail-user=YOUR_EMAIL slurm/03_v9_harmonization.sbatch
sbatch --account=YOUR_ALLOCATION --mail-user=YOUR_EMAIL slurm/04_v10_statistical_validation.sbatch
```

Submit sequentially **after confirming successful completion of each predecessor**, not all four jobs at once. Each example requests a node with a 12-hour limit. Adjust limits to your allocation and the size of your data.

## Results

The default run writes the full measurement inventory, eligible pairwise results,
scoring and QC tables, longitudinal results, and statistical validation results.
Intermediate files needed by later stages and resume checkpoints are retained.

The main v10 outputs are:

- `v10_all_candidate_statistical_audit.csv.gz`: all candidate records, including descriptive within-person associations.
- `v10_independent_original_vs_refresher_ALL.csv.gz`: independent-cohort comparisons, including SWAN overlap flags.
- `v10_related_measurements_ALL_FOR_REVIEW.csv.gz`: related-measurement comparisons (when available).
- `v10_statistical_validation_summary.json`: counts, FDR coverage and limitations.

SWAN consecutive-visit results remain in the v7 `pairs/` folder. Codebook review
and cross-source suggestions remain in v9.

Use `--extra-reports` on any stage to generate the additional review tables from
that stage. For v7 and v8, this also runs the older cross-cohort comparison
steps when using `--stage all`; those steps are not required by v9 or v10.
They can also be run separately with `--stage compare` (v7) or
`--stage replicate` (v8). Existing output directories are not cleaned automatically;
use a fresh results directory for a lean run.

Check stage summaries with:

```bash
.venv/bin/python scripts/verify_run.py --results results
```

`--full-fdr` uses all original v7 between-person tests. See
[`docs/REPRODUCIBILITY_AND_LIMITATIONS.md`](docs/REPRODUCIBILITY_AND_LIMITATIONS.md)
for interpretation and codebook review requirements.

## GitHub publishing

1. Create a **new, empty** GitHub repository, preferably private until data-use obligations are reviewed.
2. Copy or unzip this source tree, then from its root:

```bash
git init
git branch -M main
git add .
git status --short       # review every tracked path before committing
git commit -m "Add SWAN-MIDUS full-inventory discovery and validation pipeline"
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
git push -u origin main
```

**Do not copy participant data or generated restricted study exports into the repository.** The `.gitignore` blocks common data types but is not a substitute for manually reviewing `git status` / `git ls-files`. A public release also requires you to choose an appropriate open-source license; none is applied automatically here.

## Research limitations

- Automated classification and cross-study question matching are **not** clinical or codebook validation.
- MIDUS original waves may share individuals; MIDUS Refresher provides the primary independently recruited comparator here.
- SWAN repeated transitions and within-person daily associations are descriptive until participant-aware inference is performed.
- The historical v10 run reported **3,486 unmatched candidate p-values** in the full-v7-FDR linkage; review this discrepancy before claiming full reconciliation.
- The v9 script here includes the verified NumPy-`int64` JSON serialization patch missing from the original archive.

For research notes and interpretation cautions, see the documentation folder. No raw dataset or final statistical output is included in this code release.
