#!/usr/bin/env python3
"""Write Table 1 setup medians from one or more saved stats experiments."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import tomllib

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from log_registry import LogRegistry  # noqa: E402


PREDICTION = "travel/solved"
FIELDS = {
    "absolute_bias_median_mm": ("uncentered", "ame"),
    "absolute_rmse_median_mm": ("uncentered", "rmse"),
    "centered_rmse_median_mm": ("centered", "rmse"),
    "centered_bin_rmse_median_mm": ("centered", "bin_rmse"),
    "travel_std_median_mm": ("uncentered", "rms_travel"),
}


def setup_for_log(
    log_name: str,
    *,
    registry: LogRegistry,
    setup_ids: dict[str, str],
    setup_labels: dict[str, str],
) -> str:
    info = registry.resolve(log_name)
    setup_id = setup_ids.get(log_name)
    if setup_id is not None:
        return setup_labels[setup_id]
    position = " rear" if info.pipeline == "rear" else ""
    return (
        f"{info.metadata.get('bike_model', 'Unknown bike')}{position} / "
        f"pod v{info.metadata.get('pod_version', '?')}"
    )


def metric_value(
    metrics: list[dict[str, str]],
    *,
    log_name: str,
    centering: str,
    metric: str,
) -> float:
    def matching_rows(metric_name: str) -> list[dict[str, str]]:
        return [
            row
            for row in metrics
            if row["section"] == "error"
            and row["log"] == log_name
            and row["comparison"] == PREDICTION
            and row["centering"] == centering
            and row["metric"] == metric_name
        ]

    matches = matching_rows(metric)
    take_absolute = False
    if not matches and metric == "ame":
        # Stats schema 1 stored signed mean error only. AME is |ME|.
        matches = matching_rows("me")
        take_absolute = True
    if len(matches) != 1:
        raise ValueError(
            f"Expected one {centering} {metric} value for {log_name}; "
            f"found {len(matches)}"
        )
    value = float(matches[0]["value"])
    if take_absolute:
        value = abs(value)
    if not np.isfinite(value):
        raise ValueError(f"Nonfinite {centering} {metric} value for {log_name}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stats", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT
        / "experiments"
        / "imu_baseline"
        / "table-end-to-end-performance.csv",
    )
    args = parser.parse_args()

    registry = LogRegistry.load()
    spec = tomllib.loads(
        (
            REPO_ROOT
            / "cohort.toml"
        ).read_text(encoding="utf-8")
    )
    setup_ids = {
        log_name: setup_id
        for setup_id, log_names in spec["setup_logs"].items()
        for log_name in log_names
    }

    recordings: list[dict[str, object]] = []
    seen: set[str] = set()
    for folder in args.stats:
        manifest = json.loads((folder / "experiment.json").read_text(encoding="utf-8"))
        if manifest["results"]["excluded_logs"] or manifest["results"]["failures"]:
            raise ValueError(f"Table 1 requires a complete stats experiment: {folder}")
        with (folder / "metrics.csv").open(newline="", encoding="utf-8") as handle:
            metrics = list(csv.DictReader(handle))

        for log_name in manifest["selection"]["selected_logs"]:
            if log_name in seen:
                raise ValueError(f"Duplicate recording across experiments: {log_name}")
            seen.add(log_name)
            row: dict[str, object] = {
                "log": log_name,
                "setup": setup_for_log(
                    log_name,
                    registry=registry,
                    setup_ids=setup_ids,
                    setup_labels=spec["setup_labels"],
                ),
            }
            for field, (centering, metric) in FIELDS.items():
                row[field] = metric_value(
                    metrics,
                    log_name=log_name,
                    centering=centering,
                    metric=metric,
                )
            recordings.append(row)

    output_rows: list[dict[str, object]] = []
    for setup in dict.fromkeys(str(row["setup"]) for row in recordings):
        selected = [row for row in recordings if row["setup"] == setup]
        summary: dict[str, object] = {
            "setup": setup,
            "recordings": len(selected),
        }
        for field in FIELDS:
            values = [float(row[field]) for row in selected]
            q25, median, q75 = np.percentile(values, [25, 50, 75])
            summary[field] = float(median)
            summary[field.replace("_median_mm", "_iqr_mm")] = float(q75 - q25)
        output_rows.append(
            summary
        )

    if not output_rows:
        raise ValueError("No recordings found in the supplied stats experiments")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    print(args.output)


if __name__ == "__main__":
    main()
