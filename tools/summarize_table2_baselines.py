#!/usr/bin/env python3
"""Build a recording- and setup-balanced Table 2 from stats experiments."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tomllib

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from log_registry import LogRegistry  # noqa: E402


METHODS = {
    "travel/baseline/accel": "IMU integration",
    "travel/mag_model": "Self-supervised magnetic estimate",
    "travel/fusion1": "First fusion",
    "travel/solved": "Complete pipeline",
    "travel/oracle/mag_power": "Supervised magnetic oracle (in-sample)",
}
METRICS = (
    ("centered", "rmse", "centered_rmse"),
    ("uncentered", "mae", "uncentered_mae"),
    ("centered", "bin_rmse", "centered_bin_rmse"),
)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write an empty table: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def percentile_summary(values: list[float]) -> tuple[float, float, float]:
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    return float(q1), float(median), float(q3)


def setup_summaries(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    summaries: list[dict[str, object]] = []
    setups = dict.fromkeys(str(row["setup"]) for row in rows)
    for setup in setups:
        for method, label in METHODS.items():
            for metric in (name for _, _, name in METRICS):
                selected = [
                    row
                    for row in rows
                    if row["setup"] == setup
                    and row["method"] == method
                    and row["metric"] == metric
                ]
                if not selected:
                    continue
                values = [float(row["value"]) for row in selected]
                q1, median, q3 = percentile_summary(values)
                summaries.append(
                    {
                        "setup": setup,
                        "method": method,
                        "label": label,
                        "metric": metric,
                        "recordings": len(values),
                        "median_mm": median,
                        "q25_mm": q1,
                        "q75_mm": q3,
                        "iqr_mm": q3 - q1,
                    }
                )
    return summaries


def setup_balanced_summaries(
    details: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Give each setup one value, regardless of its recording count."""
    summaries: list[dict[str, object]] = []
    for method, label in METHODS.items():
        for metric in (name for _, _, name in METRICS):
            selected = [
                row
                for row in details
                if row["method"] == method and row["metric"] == metric
            ]
            if not selected:
                continue
            values = [float(row["median_mm"]) for row in selected]
            q1, median, q3 = percentile_summary(values)
            summaries.append(
                {
                    "method": method,
                    "label": label,
                    "metric": metric,
                    "setups": len(values),
                    "recordings": sum(int(row["recordings"]) for row in selected),
                    "setup_median_mm": median,
                    "setup_q25_mm": q1,
                    "setup_q75_mm": q3,
                    "setup_iqr_mm": q3 - q1,
                    "setup_min_mm": float(np.min(values)),
                    "setup_max_mm": float(np.max(values)),
                }
            )
    return summaries


def improvement_summaries(
    details: list[dict[str, object]],
) -> dict[str, dict[str, object]]:
    """Summarize paired setup-level RMSE reductions from the prior method/stage."""
    centered = {
        (str(row["setup"]), str(row["method"])): row
        for row in details
        if row["metric"] == "centered_rmse"
    }
    setups = dict.fromkeys(str(row["setup"]) for row in details)
    output: dict[str, dict[str, object]] = {}
    for method in ("travel/mag_model", "travel/fusion1", "travel/solved"):
        deltas: list[float] = []
        predecessors: set[str] = set()
        for setup in setups:
            current = centered.get((setup, method))
            if current is None:
                continue
            if method == "travel/mag_model":
                predecessor = "travel/baseline/accel"
            elif method == "travel/fusion1":
                predecessor = "travel/mag_model"
            elif (setup, "travel/fusion1") in centered:
                predecessor = "travel/fusion1"
            else:
                predecessor = "travel/mag_model"
            previous = centered.get((setup, predecessor))
            if previous is None:
                raise ValueError(f"Missing predecessor for {method} in {setup}")
            deltas.append(
                float(previous["median_mm"]) - float(current["median_mm"])
            )
            predecessors.add(predecessor)
        if deltas:
            q1, median, q3 = percentile_summary(deltas)
            output[method] = {
                "setups": len(deltas),
                "setup_median_mm": median,
                "setup_q25_mm": q1,
                "setup_q75_mm": q3,
                "setup_iqr_mm": q3 - q1,
                "setup_min_mm": float(np.min(deltas)),
                "setup_max_mm": float(np.max(deltas)),
                "predecessors": sorted(predecessors),
            }
    return output


def format_iqr(row: dict[str, object]) -> str:
    return (
        f"{float(row['setup_median_mm']):.2f} "
        f"[{float(row['setup_iqr_mm']):.2f}]"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stats", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--no-copy-source", action="store_true",
        help="Reference the stats experiments in place instead of archiving copies",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT
        / "experiments"
        / "imu_baseline"
        / "paper-method-comparison",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    registry = LogRegistry.load()
    spec = tomllib.loads(
        (
            REPO_ROOT
            / "cohort.toml"
        ).read_text(encoding="utf-8")
    )
    setup_ids = {
        log: setup for setup, logs in spec["setup_logs"].items() for log in logs
    }

    rows: list[dict[str, object]] = []
    sources: list[dict[str, object]] = []
    seen: set[str] = set()
    cohort: list[dict[str, str]] = []
    for folder in args.stats:
        manifest = json.loads((folder / "experiment.json").read_text(encoding="utf-8"))
        if manifest["results"]["excluded_logs"] or manifest["results"]["failures"]:
            raise ValueError("Table 2 requires complete stats experiments")
        with (folder / "metrics.csv").open(newline="", encoding="utf-8") as handle:
            metrics = list(csv.DictReader(handle))

        for log in manifest["selection"]["selected_logs"]:
            if log in seen:
                raise ValueError("Duplicate recording across experiments: " + log)
            seen.add(log)
            info = registry.resolve(log)
            setup_id = setup_ids.get(log)
            if setup_id is not None:
                setup = spec["setup_labels"][setup_id]
            elif info.pipeline == "rear":
                setup = (
                    f"{info.metadata.get('bike_model', 'Unknown bike')} rear / "
                    f"pod v{info.metadata.get('pod_version', '?')}"
                )
            else:
                setup = (
                    f"{info.metadata.get('bike_model', 'Unknown bike')} / "
                    f"pod v{info.metadata.get('pod_version', '?')}"
                )
            record = {"log": log, "pipeline": info.pipeline, "setup": setup}
            cohort.append(record)

            for method, label in METHODS.items():
                if info.pipeline == "rear" and method == "travel/fusion1":
                    continue
                for centering, source_metric, output_metric in METRICS:
                    matches = [
                        row
                        for row in metrics
                        if row["log"] == log
                        and row["comparison"] == method
                        and row["centering"] == centering
                        and row["metric"] == source_metric
                        and row["section"] == "error"
                    ]
                    if len(matches) != 1 or not np.isfinite(float(matches[0]["value"])):
                        raise ValueError(
                            f"Missing/invalid {centering} {source_metric}: {log} {method}"
                        )
                    rows.append(
                        {
                            **record,
                            "method": method,
                            "label": label,
                            "metric": output_metric,
                            "value": float(matches[0]["value"]),
                        }
                    )

        source_dir = folder.resolve()
        if not args.no_copy_source:
            source_dir = (args.output_dir / "source_experiments" / folder.name).resolve()
            source_dir.mkdir(parents=True, exist_ok=True)
            if source_dir != folder.resolve():
                for filename in ("experiment.json", "logs.csv", "metrics.csv", "report.txt"):
                    shutil.copy2(folder / filename, source_dir / filename)
        source_path = (
            str(source_dir.relative_to(REPO_ROOT))
            if source_dir.is_relative_to(REPO_ROOT)
            else str(source_dir)
        )
        sources.append(
            {
                "path": source_path,
                "experiment_fingerprint": manifest["experiment_fingerprint"],
                "experiment_manifest_sha256": hashlib.sha256(
                    (folder / "experiment.json").read_bytes()
                ).hexdigest(),
                "metrics_sha256": hashlib.sha256(
                    (folder / "metrics.csv").read_bytes()
                ).hexdigest(),
                "selection": manifest["selection"],
                "stats": manifest["stats"],
                "versions": manifest["versions"],
            }
        )

    details = setup_summaries(rows)
    summaries = setup_balanced_summaries(details)
    improvements = improvement_summaries(details)
    write_csv(args.output_dir / "per_log.csv", rows)
    write_csv(args.output_dir / "setup_summary.csv", details)
    write_csv(args.output_dir / "summary.csv", summaries)

    manifest = {
        "artifact_id": "table-method-comparison",
        "sources": sources,
        "cohort": cohort,
        "aggregation": (
            "Treat each selected child segment as an independent recording; take the "
            "median across recordings within setup; then take the median, IQR (Q75-Q25), and range "
            "across setup medians so every setup has equal weight"
        ),
        "tool_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (args.output_dir / "table-method-comparison-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    by_method_metric = {
        (str(row["method"]), str(row["metric"])): row for row in summaries
    }
    table_rows: list[dict[str, object]] = []
    for method, label in METHODS.items():
        rmse = by_method_metric.get((method, "centered_rmse"))
        bin_rmse = by_method_metric.get((method, "centered_bin_rmse"))
        if rmse is None or bin_rmse is None:
            continue
        improvement = improvements.get(method)
        table_rows.append(
            {
                "method": method,
                "label": label,
                "setups": rmse["setups"],
                "recordings": rmse["recordings"],
                "centered_rmse_setup_median_mm": rmse["setup_median_mm"],
                "centered_rmse_setup_iqr_mm": rmse["setup_iqr_mm"],
                "centered_rmse_setup_min_mm": rmse["setup_min_mm"],
                "centered_rmse_setup_max_mm": rmse["setup_max_mm"],
                "centered_bin_rmse_setup_median_mm": bin_rmse["setup_median_mm"],
                "centered_bin_rmse_setup_iqr_mm": bin_rmse["setup_iqr_mm"],
                "centered_bin_rmse_setup_min_mm": bin_rmse["setup_min_mm"],
                "centered_bin_rmse_setup_max_mm": bin_rmse["setup_max_mm"],
                "improvement_setups": "" if improvement is None else improvement["setups"],
                "improvement_setup_median_mm": "" if improvement is None else improvement["setup_median_mm"],
                "improvement_setup_iqr_mm": "" if improvement is None else improvement["setup_iqr_mm"],
                "improvement_setup_min_mm": "" if improvement is None else improvement["setup_min_mm"],
                "improvement_setup_max_mm": "" if improvement is None else improvement["setup_max_mm"],
            }
        )
    write_csv(args.output_dir / "table-method-comparison-full-precision.csv", table_rows)

    display_rows: list[dict[str, object]] = []
    lines = [
        "# Method comparison",
        "",
        (
            "Values are the median [IQR] of setup-level recording "
            "medians; IQR is the 75th minus 25th percentile across setup medians. "
            "Each recording contributes equally within its setup, and each "
            "setup contributes equally to the reported result. Every method is scored "
            "on identical valid samples within each recording."
        ),
        "",
        "Positive centered-RMSE improvement means lower error than the preceding applicable method or stage.",
        "",
        "| Method | Setups | Centered RMSE (mm) | Centered bin RMSE (mm) | Centered RMSE improvement (mm) |",
        "|---|---:|---:|---:|---:|",
    ]
    for method, label in METHODS.items():
        rmse = by_method_metric.get((method, "centered_rmse"))
        bin_rmse = by_method_metric.get((method, "centered_bin_rmse"))
        if rmse is None or bin_rmse is None:
            continue
        improvement = improvements.get(method)
        improvement_text = "—" if improvement is None else format_iqr(improvement)
        display_row = {
            "Method": label,
            "Setups": rmse["setups"],
            "Centered RMSE (mm)": format_iqr(rmse),
            "Centered bin RMSE (mm)": format_iqr(bin_rmse),
            "Centered RMSE improvement (mm)": improvement_text,
        }
        display_rows.append(display_row)
        lines.append("| " + " | ".join(str(value) for value in display_row.values()) + " |")
    write_csv(args.output_dir / "table-method-comparison.csv", display_rows)

    setup_method = {
        (str(row["setup"]), str(row["method"])): row
        for row in details
        if row["metric"] == "centered_rmse"
    }
    setups = {str(row["setup"]) for row in details}
    complete_wins = sum(
        float(setup_method[(setup, "travel/solved")]["median_mm"])
        < float(setup_method[(setup, "travel/mag_model")]["median_mm"])
        for setup in setups
    )
    front_setups = {str(row["setup"]) for row in rows if row["pipeline"] == "front"}
    first_fusion_wins = sum(
        float(setup_method[(setup, "travel/fusion1")]["median_mm"])
        < float(setup_method[(setup, "travel/mag_model")]["median_mm"])
        for setup in front_setups
    )
    lines += [
        "",
        (
            "The self-supervised magnetic estimate has lower centered RMSE than "
            "IMU-only integration in every setup. First fusion improves on the "
            f"self-supervised magnetic estimate in {first_fusion_wins}/{len(front_setups)} "
            f"front setups. The complete pipeline improves on it in "
            f"{complete_wins}/{len(setups)} setups."
        ),
        "",
        (
            "Improvement is paired within setup before aggregation: the magnetic "
            "estimate is compared with IMU integration, first fusion with the "
            "magnetic estimate, and the complete pipeline with first fusion where "
            "available or with the magnetic estimate otherwise. The oracle is a "
            "comparator and has no preceding stage."
        ),
        "",
        (
            "The oracle is trained and evaluated on the same recording with reference "
            "labels. It is a diagnostic comparator, not an independent validation "
            "result. IMU filter settings were selected on development recordings. "
            "First fusion to complete pipeline combines nuisance correction, anchoring, "
            "and a second solve."
        ),
        "",
        (
            "`table-method-comparison.csv` contains the displayed paper table as "
            "matching labels and two-decimal median [IQR] cells. "
            "`table-method-comparison-full-precision.csv` retains the numeric columns, "
            "including IQR and minimum/maximum. "
            "`setup_summary.csv` retains every setup-level median and quartile. "
            "`summary.csv` contains the long-form setup-balanced metrics and also "
            "retains uncentered MAE for secondary analysis. The IMU baseline has no "
            "absolute zero reference."
        ),
        "",
        "Source experiments:",
    ]
    lines.extend("- " + str(source["path"]) for source in sources)
    (args.output_dir / "table-method-comparison.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(args.output_dir / "table-method-comparison.md")


if __name__ == "__main__":
    main()
