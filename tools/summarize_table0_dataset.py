#!/usr/bin/env python3
"""Generate the paper setup/cohort table from complete saved stats experiments."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from summarize_table1_performance import REPO_ROOT, LogRegistry, metric_value


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stats', type=Path, nargs='+', required=True)
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=REPO_ROOT / 'reports' / 'paper-validation-setups',
    )
    args = parser.parse_args()
    registry = LogRegistry.load()
    recordings, sources = [], []
    seen = set()
    for folder in args.stats:
        manifest = json.loads((folder / 'experiment.json').read_text())
        if manifest['results']['excluded_logs'] or manifest['results']['failures']:
            raise ValueError(f'Complete experiments required: {folder}')
        with (folder / 'metrics.csv').open(newline='') as handle:
            metrics = list(csv.DictReader(handle))
        source = folder.resolve()
        sources.append({
            'experiment': str(source.relative_to(REPO_ROOT) if source.is_relative_to(REPO_ROOT) else source),
            'experiment_fingerprint': manifest['experiment_fingerprint'],
            'metrics_sha256': hashlib.sha256((folder / 'metrics.csv').read_bytes()).hexdigest(),
        })
        for log in manifest['selection']['selected_logs']:
            if log in seen:
                raise ValueError(f'Duplicate recording: {log}')
            seen.add(log)
            info = registry.resolve(log)
            meta = info.metadata
            duration = metric_value(metrics, log_name=log,
                                    centering='uncentered', metric='t')
            if not np.isfinite(duration) or duration <= 0:
                raise ValueError(f'Invalid duration for {log}')
            recordings.append({
                'log': log,
                'bike': meta['bike_model'],
                'position': info.pipeline,
                'pod_version': meta['pod_version'],
                'suspension': meta['fork_model'] if info.pipeline == 'front' else 'Horst-link rear linkage',
                'nominal_travel_mm': meta[f'{info.pipeline}_travel_mm'],
                'duration_s': duration,
                'reference_travel_std_mm': metric_value(metrics, log_name=log,
                    centering='uncentered', metric='rms_travel'),
                'source_experiment': manifest['id'],
            })
    if not recordings:
        raise ValueError('No recordings in supplied experiments')
    group_fields = ['bike', 'position', 'pod_version', 'suspension', 'nominal_travel_mm']
    groups = {}
    for row in recordings:
        key = tuple(row[f] for f in group_fields)
        groups.setdefault(key, []).append(row)
    summaries = []
    for key, members in groups.items():
        summary = dict(zip(group_fields, key))
        summary['recordings'] = len(members)
        for field, unit in [('duration', 's'), ('reference_travel_std', 'mm')]:
            q25, median, q75 = np.percentile([r[f'{field}_{unit}'] for r in members], [25, 50, 75])
            summary[f'{field}_median_{unit}'] = float(median)
            summary[f'{field}_iqr_{unit}'] = float(q75 - q25)
        summaries.append(summary)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / 'table-validation-setups-full-precision.csv', summaries)
    write_csv(out / 'table-validation-setups-recordings.csv', recordings)
    note = (
        'Duration and reference-travel standard deviation are median [IQR] across '
        'recordings; IQR = 75th minus 25th percentile. Duration is evaluated time '
        '(saved travel/solved metric t: evaluation-mask sample count times inferred '
        'sample interval, truncated to whole seconds by the stats exporter). '
        'Reference-travel standard deviation is the '
        'population standard deviation (ddof=0) within each recording on the saved '
        'travel/solved evaluation support, including activity, quality, and common '
        'finite-method masks. Selected child segments count independently.'
    )
    formatted_rows = []
    for r in summaries:
        formatted_rows.append({
            'Bike': str(r['bike']),
            'Position': r['position'].title(),
            'Fork/linkage': str(r['suspension']),
            'Travel (mm)': str(r['nominal_travel_mm']),
            'Recordings': str(r['recordings']),
            'Evaluated duration (s)': f"{r['duration_median_s']:.1f} [{r['duration_iqr_s']:.1f}]",
            'Reference travel SD (mm)': (
                f"{r['reference_travel_std_median_mm']:.1f} "
                f"[{r['reference_travel_std_iqr_mm']:.1f}]"
            ),
        })
    write_csv(out / 'table-validation-setups.csv', formatted_rows)
    lines = ['# Validation setups and recording cohort', '',
             '| ' + ' | '.join(formatted_rows[0]) + ' |',
             '|---|---|---|---:|---:|---:|---:|']
    for row in formatted_rows:
        lines.append('| ' + ' | '.join(row.values()) + ' |')
    (out / 'table-validation-setups.md').write_text(
        '\n'.join(lines) + '\n\n' + note + '\n'
    )
    (out / 'table-validation-setups-manifest.json').write_text(json.dumps({
        'artifact_id': 'table-validation-setups',
        'sources': sources,
        'registry_sha256': hashlib.sha256(registry.path.read_bytes()).hexdigest(),
        'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'definitions': note,
        'recordings': len(recordings),
    }, indent=2) + '\n')
    print((out / 'table-validation-setups.md').read_text())


if __name__ == '__main__':
    main()
