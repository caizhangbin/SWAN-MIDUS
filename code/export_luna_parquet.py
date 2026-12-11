#!/usr/bin/env python3
"""Export aggregate association and cohort comparison results for Luna."""
import argparse
import re
from pathlib import Path

import pandas as pd


STAGE_NAMES = {
    'v7': 'discovery',
    'v7_1': 'discovery',
    'v7_2': 'discovery',
    'v8': 'qc',
    'v9': 'harmonization',
    'v10': 'validation',
}


def clean_column(name):
    pattern = r'(?<![A-Za-z0-9])(?:v7_[12]|v10|v[789])(?![A-Za-z0-9])'
    return re.sub(pattern, lambda m: STAGE_NAMES[m.group().lower()], name,
                  flags=re.IGNORECASE)


def read_table(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, low_memory=False, keep_default_na=False,
                        na_values=[''], dtype_backend='numpy_nullable',
                        float_precision='round_trip')
    names = [clean_column(c) for c in frame.columns]
    if len(set(names)) != len(names):
        raise ValueError(f'Column names collide after renaming: {path}')
    frame.columns = names
    return frame


def require_columns(frame, columns):
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')


def write_table(frame, path):
    import pyarrow.parquet as pq

    temporary = path.with_suffix('.tmp.parquet')
    try:
        frame.to_parquet(temporary, engine='pyarrow', compression='zstd',
                         index=False)
        metadata = pq.ParquetFile(temporary)
        if (metadata.metadata.num_rows != len(frame)
                or metadata.schema_arrow.names != list(frame.columns)):
            raise RuntimeError(f'Parquet verification failed: {path}')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    print(f'{path}: {len(frame):,} rows, {len(frame.columns)} columns')


def replication_mask(series):
    values = series.astype('string').str.strip().str.lower()
    allowed = {'true', 'false', '1', '0', '1.0', '0.0', 'yes', 'no'}
    invalid = values.notna() & ~values.isin(allowed)
    if invalid.any():
        raise ValueError(f'Unexpected replication flags: {values[invalid].unique()}')
    return values.isin({'true', '1', '1.0', 'yes'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', required=True, type=Path)
    parser.add_argument('--comparisons', type=Path,
                        help='Optional independent MIDUS cohort comparison CSV')
    parser.add_argument('--out', type=Path, default=Path('results/luna_export'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    audit = read_table(args.audit)
    require_columns(audit, ['source', 'study_id', 'analysis', 'feature_a',
                            'feature_b', 'r', 'n_observations', 'p_value'])
    write_table(audit, args.out / 'luna_associations.parquet')
    del audit

    if args.comparisons is not None:
        comparisons = read_table(args.comparisons)
        flag = 'validation_provisional_replication_signal'
        require_columns(comparisons, ['match_key', 'original_r', 'refresher_r', flag])
        selected = replication_mask(comparisons[flag])
        write_table(comparisons, args.out / 'luna_cohort_comparisons.parquet')
        write_table(comparisons.loc[selected], args.out / 'luna_replication_signals.parquet')


if __name__ == '__main__':
    main()
