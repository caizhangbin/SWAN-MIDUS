#!/usr/bin/env python3
"""Check the output summaries of completed analysis stages."""
import argparse
import json
from pathlib import Path

STAGES = {
    'inventory': ('cross_dataset_inventory/inventory_summary.json',),
    'discovery': ('association_discovery/prepare_summary.json', 'association_discovery/screen_summary.json'),
    'longitudinal': ('association_discovery/swan_longitudinal_summary.json',),
    'qc': ('measurement_quality_control/qc_audit_summary.json', 'measurement_quality_control/qc_filter_summary.json'),
    'harmonization': ('cross_cohort_harmonization/harmonization_prepare_summary.json', 'cross_cohort_harmonization/harmonization_summary.json'),
    'validation': ('statistical_validation/statistical_validation_summary.json',),
    'random_forest': ('random_forest/rf_summary.json',),
    'elastic_net': ('elastic_net/en_summary.json',),
}
DEFAULT_STAGES = ['inventory', 'discovery', 'qc', 'harmonization', 'validation']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('results'))
    parser.add_argument('--stage', choices=list(STAGES), action='append', help='Check one or more stages; default checks discovery through validation.')
    args = parser.parse_args()
    failed = False
    for stage in args.stage or DEFAULT_STAGES:
        for relative in STAGES[stage]:
            path = args.results / relative
            try:
                payload = json.loads(path.read_text())
                if not isinstance(payload, dict):
                    raise ValueError('Expected a JSON object')
            except (OSError, ValueError) as exc:
                print(f'{stage}: {path}: {exc}')
                failed = True
                continue
            print(f'{stage}: {path} OK')
            errors = payload.get('errors', 0) or payload.get('dta_files_failed', 0)
            counts = payload.get('status_counts', {})
            errors = errors or counts.get('error', 0) or counts.get('missing_input', 0)
            if errors:
                print(f'  Input or processing errors: {errors}')
                failed = True
            scan = payload.get('full_discovery_fdr_scan') or {}
            unmatched = scan.get('candidate_p_values_not_located_in_original_discovery', 0)
            if unmatched:
                print(f'  Unmatched FDR p-values: {unmatched}')
    raise SystemExit(int(failed))


if __name__ == '__main__':
    main()
