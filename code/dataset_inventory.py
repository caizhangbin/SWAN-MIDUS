#!/usr/bin/env python3
"""Read variable and response labels from SWAN and MIDUS Stata files."""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

# Broad, intentionally high-recall candidate detector. These are REVIEW flags,
# not a final list of approved symptom measurements.
CONCEPT_PATTERNS = {
    "sleep": r"\bsleep(?:ing|iness)?\b|\basleep\b|insomnia|\bawake\b|awaken|\bwaking\b|\bwake\b|\bsnor\w*|\bnap(?:s|ping)?\b|restless nights?",
    "vasomotor": r"hot[ -]?(?:flash|flush)|night[ -]?sweat|cold[ -]?sweat|\bsweat(?:ing|s)?\b|chill(?:s)?|vasomotor",
    "mood_anxiety": r"depress|\bblue\b|\bsad(?:ness)?\b|anxi|nervou|irritab|mood|fear|panic|\bworr|stress|\bcry|tearful|loneliness|distress",
    "cognitive": r"forget|memor(?:y|ies)|cognit|concentrat|confus|attent(?:ion|ive)|brain fog",
    "pain_musculoskeletal": r"\bpain\w*\b|\bach(?:e|es|ing)\b|headache|stiff|soreness|cramp|joint|muscle|arthritis|backache",
    "fatigue_energy": r"fatigu|\btired\b|exhaust|\benergy\b|worn out|weakness|letharg",
    "genitourinary_reproductive": r"vagin|vulv|\burinar|\bbladder\b|menstru|\bperiods?\b|\bbleed|\bspotting\b|dryness|sexual|intercourse|menopaus",
    "gastrointestinal": r"constipat|diarrh|nause|bloat|stomachache|abdominal (?:pain|cramp)|heartburn|indigestion",
    "cardiopulmonary_autonomic": r"palpitat|heart (?:racing|pounding)|\bdizz|lightheaded|shortness of breath|breathless|chest pain",
    "other_physical_symptoms": r"\bsymptoms?\b|discomfort|itch(?:ing)?|tingling|numbness|tremor|swelling|\bcough\b|fever",
}
COMPILED = {name: re.compile(pattern, re.I) for name, pattern in CONCEPT_PATTERNS.items()}


def write_csv(path: Path, rows, columns):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def study_info(file: Path, root: Path):
    rel = file.relative_to(root)
    source = rel.parts[0] if rel.parts else "UNKNOWN"
    study = next((s for s in rel.parts if re.fullmatch(r"ICPSR_\d+", s, re.I)), "unknown")
    section = next((s for s in rel.parts if re.fullmatch(r"DS\d+", s, re.I)), "unknown")
    # Study ID + file = analysis table; do not infer which SWAN visit it represents.
    return source, study, section, str(rel)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra-reports", action="store_true", help="Write additional review tables.")
    parser.add_argument("--root", type=Path, default=Path("data"), help="Folder containing MIDUS/ and SWAN/")
    parser.add_argument("--out", type=Path, default=Path("results/cross_dataset_inventory"))
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    paths = sorted(list((root / "MIDUS").rglob("*.dta")) + list((root / "SWAN").rglob("*.dta")))
    if not paths:
        raise SystemExit(f"No .dta files found in {root}/MIDUS and {root}/SWAN")

    files, variables, candidates, errors = [], [], [], []
    for ix, path in enumerate(paths, 1):
        source, study, section, rel = study_info(path, root)
        row = {"source": source, "study_id": study, "section": section,
               "file": rel, "size_mb": round(path.stat().st_size / (1024 ** 2), 2)}
        try:
            # iterator=True only reads metadata until rows are requested.
            with pd.read_stata(path, iterator=True, convert_categoricals=False) as reader:
                labels = reader.variable_labels() or {}
                value_labels = reader.value_labels() or {}
                row["n_variables"] = len(labels)
                row["n_rows_header"] = getattr(reader, "_nobs", "")
                row["status"] = "ok"
                for variable, question_label in labels.items():
                    question_label = str(question_label or "").strip()
                    matched = [concept for concept, pattern in COMPILED.items()
                               if pattern.search(f"{variable} {question_label}")]
                    options = value_labels.get(variable) or {}
                    option_json = json.dumps({str(k): str(v) for k, v in options.items()},
                                             ensure_ascii=False, sort_keys=True)
                    item = {
                        "source": source, "study_id": study, "section": section,
                        "file": rel, "variable": variable,
                        "variable_label": question_label,
                        "value_labels_json": option_json,
                        "symptom_review_candidate": bool(matched),
                        "possible_concepts": ";".join(matched),
                        "review_status": "needs_manual_codebook_review" if matched else "not_keyword_flagged",
                    }
                    variables.append(item)
                    if matched:
                        candidates.append(item)
        except Exception as exc:
            row["status"] = "error"
            row["error"] = f"{type(exc).__name__}: {exc}"
            errors.append(row.copy())
        files.append(row)
        print(f"[{ix:02d}/{len(paths)}] {source:5s} {study}/{section} "
              f"{row.get('n_variables', 'ERROR')} variables: {path.name}", flush=True)

    file_cols = ["source", "study_id", "section", "file", "size_mb", "n_rows_header", "n_variables", "status", "error"]
    var_cols = ["source", "study_id", "section", "file", "variable", "variable_label", "value_labels_json",
                "symptom_review_candidate", "possible_concepts", "review_status"]
    write_csv(out / "dataset_files.csv", files, file_cols)
    write_csv(out / "all_variables.csv", variables, var_cols)
    if args.extra_reports:
        write_csv(out / "symptom_candidates_FOR_REVIEW.csv", candidates, var_cols)
    if errors:
        write_csv(out / "read_errors.csv", errors, file_cols)

    # A study may have multiple data sections; counts are unverified candidate variable appearances,
    # not numbers of distinct clinical questions or independent cohorts.
    counts = defaultdict(lambda: defaultdict(set))
    for item in candidates:
        for concept in item["possible_concepts"].split(";"):
            counts[(item["source"], item["study_id"])][concept].add((item["file"], item["variable"]))
    matrix = []
    for key, by_concept in sorted(counts.items()):
        matrix.append({"source": key[0], "study_id": key[1],
                       **{concept: len(by_concept.get(concept, set())) for concept in CONCEPT_PATTERNS}})
    if args.extra_reports:
        write_csv(out / "concept_coverage_by_study.csv", matrix,
                  ["source", "study_id", *CONCEPT_PATTERNS.keys()])
    report = {
        "root_scanned": str(root), "dta_files_found": len(paths),
        "dta_files_read": sum(f.get("status") == "ok" for f in files),
        "dta_files_failed": len(errors), "variable_appearances": len(variables),
        "keyword_flagged_variable_appearances": len(candidates),
        "distinct_studies_by_source": {src: sorted({f["study_id"] for f in files if f["source"] == src})
                                       for src in ["MIDUS", "SWAN"]},
        "warning": "All symptom flags are unverified keyword matches. Examine source codebooks and "
                   "response scales before correlating or harmonizing. Participant-level rows were not read.",
    }
    (out / "inventory_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nFiles inspected: {report['dta_files_read']}/{len(paths)}; "
          f"variable appearances: {len(variables):,}; "
          f"candidate appearances: {len(candidates):,}")
    print(f"Outputs saved to: {out}")


if __name__ == "__main__":
    main()
