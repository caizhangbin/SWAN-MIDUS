#!/usr/bin/env python3
"""Check that the expected stage summaries exist; don't read individual records."""
import argparse
import json
from pathlib import Path

EXPECTED = {
    'v7': 'full_discovery_v7_1/screen_summary.json',
    'v8': 'full_discovery_v8/v8_filter_summary.json',
    'v9_prepare': 'full_discovery_v9/v9_prepare_summary.json',
    'v9_harmonization': 'full_discovery_v9/v9_harmonization_summary.json',
    'v10': 'full_discovery_v10/v10_statistical_validation_summary.json',
}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=Path('results'))
    args=parser.parse_args()
    failed=False
    for stage, rel in EXPECTED.items():
        path=args.results/rel
        if not path.is_file():
            print(f'{stage}: MISSING ({path})')
            failed=True
            continue
        try:
            payload=json.loads(path.read_text())
        except (OSError,json.JSONDecodeError) as e:
            print(f'{stage}: INVALID JSON ({e})')
            failed=True
            continue
        print(f'{stage}: present ({path}; version={payload.get("version", "not recorded")})')
        if stage=='v7' and payload.get('errors',0):
            print(f'  WARNING: v7 screening errors={payload["errors"]}')
            failed=True
        if stage=='v10':
            scan=payload.get('full_v7_fdr_scan',{})
            if scan and scan.get('candidate_p_values_not_located_in_original_v7',0):
                print('  WARNING: some candidate p-values were not linked back to v7; see summary')
    raise SystemExit(1 if failed else 0)

if __name__=='__main__': main()
