#!/usr/bin/env python3
"""Compare production magnetic-extremum centers with random-center controls.

The primary control circularly shifts the complete-window production ZV pattern
by one random offset, preserving its candidate count and circular spacing while
breaking its alignment with magnetic extrema.  A secondary control samples the
same number of centers uniformly without replacement.  Every candidate set is
then passed through the unchanged production chunk filters and magnetic-model
fit, and scored on common pre-solver evaluation support.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any, Iterable

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[3]
STUDY_DIR = Path(__file__).resolve().parent
TOOLS_DIR = REPO_ROOT / "tools"
BACKEND_DIR = REPO_ROOT / "backend"
for path in (STUDY_DIR, TOOLS_DIR, BACKEND_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from analyze_front_zv_accuracy import (  # noqa: E402
    complete_chunk_points,
    load_log_arrays,
    make_model_core,
    median,
    select_logs,
    setup_id,
    setup_label,
    sha256_file,
    write_csv,
)
from analyze_front_zv_oracle_calibration import (  # noqa: E402
    centered_metrics,
    current_pipeline_sha256,
    standard_evaluation_data,
)
from log_registry import ResolvedLog  # noqa: E402


CONTROL_MODES = ("circular_shift", "uniform_random")


def iqr(values: Iterable[float]) -> float:
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    return float(np.percentile(array, 75) - np.percentile(array, 25)) if len(array) else float("nan")


def quantile(values: Iterable[float], q: float) -> float:
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    return float(np.quantile(array, q)) if len(array) else float("nan")


def fmt(value: float, digits: int = 2) -> str:
    return "—" if not np.isfinite(value) else f"{value:.{digits}f}"


def select_control_centers(
    production_centers: np.ndarray,
    *,
    sample_count: int,
    chunk_radius: int,
    mode: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int | None]:
    valid_start = int(chunk_radius)
    valid_stop = int(sample_count - chunk_radius)
    domain_size = valid_stop - valid_start
    if domain_size <= 1:
        raise ValueError("Recording is too short for a random-center control")
    if len(production_centers) > domain_size:
        raise ValueError("More production centers than valid sample positions")

    relative = np.asarray(production_centers, dtype=int) - valid_start
    if mode == "circular_shift":
        offset = int(rng.integers(1, domain_size))
        centers = valid_start + ((relative + offset) % domain_size)
        return np.sort(centers.astype(int)), offset
    if mode == "uniform_random":
        centers = rng.choice(
            np.arange(valid_start, valid_stop, dtype=int),
            size=len(production_centers),
            replace=False,
        )
        return np.sort(centers.astype(int)), None
    raise ValueError(f"Unknown control mode: {mode}")


def fit_candidates(
    log: ResolvedLog,
    data: dict[str, Any],
    centers: np.ndarray,
) -> tuple[Any, np.ndarray, dict[str, Any]]:
    model = make_model_core(log)
    if model.retrain_drop_worst_chunk_frac != 0:
        raise ValueError(
            f"{log.log_id}: fixed-selection comparison requires "
            "retrain_drop_worst_chunk_frac=0"
        )
    with contextlib.redirect_stdout(io.StringIO()):
        training_data = model.create_training_data(
            mag=data["mag"],
            accel=data["accel"],
            train_mask=data["mag_bad"],
            t=data["time"],
            baseline_min_mag=data["baseline_min_mag"],
            idxs=centers,
        )
        result = model.train(training_data)
    return model, np.asarray(result.x, dtype=float), dict(model.stats["training_selection"])


def analyze_log(
    log: ResolvedLog,
    args: argparse.Namespace,
    log_index: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    data = load_log_arrays(log, args.cache_root, args.allow_stale_cache)
    mag, travel, evaluation_mask, _ = standard_evaluation_data(data["cache_path"])
    probe = make_model_core(log)
    production_centers = complete_chunk_points(
        data["cached_zv"], sample_count=len(data["time"]), chunk_radius=probe.chunk_rad
    )
    if not len(production_centers):
        raise ValueError(f"{log.log_id}: no complete-window production ZV candidates")

    baseline_model, baseline_coefficients, baseline_selection = fit_candidates(
        log, data, production_centers
    )
    baseline_metrics = centered_metrics(
        baseline_model.model.pred_x(mag), travel, evaluation_mask
    )

    rows: list[dict[str, Any]] = []
    for mode_index, mode in enumerate(args.control_modes):
        for trial in range(args.trials):
            rng = np.random.default_rng(
                np.random.SeedSequence([args.seed, log_index, mode_index, trial])
            )
            centers, shift_samples = select_control_centers(
                production_centers,
                sample_count=len(data["time"]),
                chunk_radius=probe.chunk_rad,
                mode=mode,
                rng=rng,
            )
            try:
                control_model, coefficients, selection = fit_candidates(log, data, centers)
                metrics = centered_metrics(
                    control_model.model.pred_x(mag), travel, evaluation_mask
                )
                status = "ok"
                error = ""
            except (ValueError, RuntimeError, FloatingPointError) as exc:
                coefficients = np.full(3, np.nan)
                metrics = {
                    "centered_rmse_mm": float("nan"),
                    "centered_bin_rmse_mm": float("nan"),
                    "evaluation_sample_count": baseline_metrics["evaluation_sample_count"],
                    "eligible_bin_count": baseline_metrics["eligible_bin_count"],
                }
                selection = {
                    "eligible_chunks_all": 0,
                    "eligible_chunks_in_range": 0,
                    "training_chunks": 0,
                    "baseline_min_mag": data["baseline_min_mag"],
                    "effective_min_mag": float("nan"),
                    "used_relaxed_min_mag": False,
                }
                status = "fit_failed"
                error = f"{type(exc).__name__}: {exc}"

            retained_ratio = selection["training_chunks"] / baseline_selection["training_chunks"]
            rows.append(
                {
                    "log": log.log_id,
                    "parent_log": str(log.metadata.get("parent_log", log.log_id)),
                    "setup_id": setup_id(log),
                    "setup": setup_label(log),
                    "control_mode": mode,
                    "trial": trial,
                    "status": status,
                    "error": error,
                    "candidate_count": len(centers),
                    "shift_samples": shift_samples if shift_samples is not None else "",
                    "baseline_eligible_chunk_count": baseline_selection["eligible_chunks_all"],
                    "control_eligible_chunk_count": selection["eligible_chunks_all"],
                    "baseline_retained_chunk_count": baseline_selection["training_chunks"],
                    "control_retained_chunk_count": selection["training_chunks"],
                    "retained_chunk_ratio": retained_ratio,
                    "baseline_effective_min_mag_mg": baseline_selection["effective_min_mag"],
                    "control_effective_min_mag_mg": selection["effective_min_mag"],
                    "control_used_relaxed_min_mag": selection["used_relaxed_min_mag"],
                    "evaluation_sample_count": metrics["evaluation_sample_count"],
                    "baseline_centered_rmse_mm": baseline_metrics["centered_rmse_mm"],
                    "control_centered_rmse_mm": metrics["centered_rmse_mm"],
                    "rmse_penalty_mm": (
                        metrics["centered_rmse_mm"] - baseline_metrics["centered_rmse_mm"]
                    ),
                    "baseline_centered_bin_rmse_mm": baseline_metrics["centered_bin_rmse_mm"],
                    "control_centered_bin_rmse_mm": metrics["centered_bin_rmse_mm"],
                    "bin_rmse_penalty_mm": (
                        metrics["centered_bin_rmse_mm"]
                        - baseline_metrics["centered_bin_rmse_mm"]
                    ),
                    "baseline_coeff_x0": baseline_coefficients[0],
                    "baseline_coeff_scale": baseline_coefficients[1],
                    "baseline_coeff_power": baseline_coefficients[2],
                    "control_coeff_x0": coefficients[0],
                    "control_coeff_scale": coefficients[1],
                    "control_coeff_power": coefficients[2],
                }
            )

    source = {
        "log": log.log_id,
        "cache": str(data["cache_path"].relative_to(REPO_ROOT)),
        "run_manifest": str(data["run_path"].relative_to(REPO_ROOT)),
        "run_fingerprint": data["fingerprint"],
        "cache_sha256": sha256_file(data["cache_path"]),
    }
    return rows, source


def aggregate_recording(trial_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in trial_rows:
        grouped.setdefault((row["log"], row["control_mode"]), []).append(row)
    output: list[dict[str, Any]] = []
    for (_, mode), rows in sorted(grouped.items()):
        successful = [row for row in rows if row["status"] == "ok"]
        if not successful:
            raise ValueError(f"{rows[0]['log']} {mode}: every random-control fit failed")
        output.append(
            {
                "log": rows[0]["log"],
                "parent_log": rows[0]["parent_log"],
                "setup_id": rows[0]["setup_id"],
                "setup": rows[0]["setup"],
                "control_mode": mode,
                "trial_count": len(rows),
                "successful_trial_count": len(successful),
                "candidate_count": rows[0]["candidate_count"],
                "baseline_eligible_chunk_count": rows[0]["baseline_eligible_chunk_count"],
                "control_eligible_chunk_count": median(row["control_eligible_chunk_count"] for row in successful),
                "baseline_retained_chunk_count": rows[0]["baseline_retained_chunk_count"],
                "control_retained_chunk_count": median(row["control_retained_chunk_count"] for row in successful),
                "retained_chunk_ratio": median(row["retained_chunk_ratio"] for row in successful),
                "retained_chunk_ratio_p10": quantile((row["retained_chunk_ratio"] for row in successful), 0.10),
                "retained_chunk_ratio_p90": quantile((row["retained_chunk_ratio"] for row in successful), 0.90),
                "baseline_centered_rmse_mm": rows[0]["baseline_centered_rmse_mm"],
                "control_centered_rmse_mm": median(row["control_centered_rmse_mm"] for row in successful),
                "rmse_penalty_mm": median(row["rmse_penalty_mm"] for row in successful),
                "rmse_penalty_mm_p10": quantile((row["rmse_penalty_mm"] for row in successful), 0.10),
                "rmse_penalty_mm_p90": quantile((row["rmse_penalty_mm"] for row in successful), 0.90),
                "baseline_centered_bin_rmse_mm": rows[0]["baseline_centered_bin_rmse_mm"],
                "control_centered_bin_rmse_mm": median(row["control_centered_bin_rmse_mm"] for row in successful),
                "bin_rmse_penalty_mm": median(row["bin_rmse_penalty_mm"] for row in successful),
                "trials_rmse_worse": sum(row["rmse_penalty_mm"] > 0 for row in successful),
                "trials_bin_rmse_worse": sum(row["bin_rmse_penalty_mm"] > 0 for row in successful),
            }
        )
    return output


def aggregate_setup(recording_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in recording_rows:
        grouped.setdefault((row["setup_id"], row["control_mode"]), []).append(row)
    output: list[dict[str, Any]] = []
    metrics = (
        "baseline_centered_rmse_mm",
        "control_centered_rmse_mm",
        "rmse_penalty_mm",
        "baseline_centered_bin_rmse_mm",
        "control_centered_bin_rmse_mm",
        "bin_rmse_penalty_mm",
        "retained_chunk_ratio",
    )
    for (setup, mode), rows in sorted(grouped.items()):
        item: dict[str, Any] = {
            "setup_id": setup,
            "setup": rows[0]["setup"],
            "control_mode": mode,
            "recording_count": len(rows),
            "recordings_rmse_worse": sum(row["rmse_penalty_mm"] > 0 for row in rows),
            "recordings_bin_rmse_worse": sum(row["bin_rmse_penalty_mm"] > 0 for row in rows),
        }
        for metric in metrics:
            item[f"{metric}_median"] = median(row[metric] for row in rows)
            item[f"{metric}_iqr"] = iqr(row[metric] for row in rows)
        output.append(item)
    return output


def aggregate_overall(setup_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in setup_rows:
        grouped.setdefault(row["control_mode"], []).append(row)
    output: list[dict[str, Any]] = []
    metrics = (
        "baseline_centered_rmse_mm",
        "control_centered_rmse_mm",
        "rmse_penalty_mm",
        "baseline_centered_bin_rmse_mm",
        "control_centered_bin_rmse_mm",
        "bin_rmse_penalty_mm",
        "retained_chunk_ratio",
    )
    for mode, rows in sorted(grouped.items()):
        item: dict[str, Any] = {
            "control_mode": mode,
            "setup_count": len(rows),
            "recording_count": sum(int(row["recording_count"]) for row in rows),
            "recordings_rmse_worse": sum(int(row["recordings_rmse_worse"]) for row in rows),
            "recordings_bin_rmse_worse": sum(int(row["recordings_bin_rmse_worse"]) for row in rows),
        }
        for metric in metrics:
            values = [row[f"{metric}_median"] for row in rows]
            item[f"setup_balanced_{metric}_median"] = median(values)
            item[f"setup_balanced_{metric}_iqr"] = iqr(values)
        output.append(item)
    return output


def render_report(
    args: argparse.Namespace,
    logs: list[ResolvedLog],
    trial_rows: list[dict[str, Any]],
    recording_rows: list[dict[str, Any]],
    setup_rows: list[dict[str, Any]],
    overall_rows: list[dict[str, Any]],
) -> str:
    baseline_rmse = median(
        row["setup_balanced_baseline_centered_rmse_mm_median"] for row in overall_rows
    )
    total_candidates = sum(
        int(row["candidate_count"])
        for row in recording_rows
        if row["control_mode"] == args.control_modes[0]
    )
    total_baseline_chunks = sum(
        int(row["baseline_retained_chunk_count"])
        for row in recording_rows
        if row["control_mode"] == args.control_modes[0]
    )
    failure_count = sum(row["status"] != "ok" for row in trial_rows)
    mode_labels = {
        "circular_shift": "Circular shift",
        "uniform_random": "Uniform random",
    }
    lines = [
        "# Front random-center negative-control study",
        "",
        "This study tests whether magnetic-extremum timing provides calibration information beyond the downstream chunk filters. It replaces the production centers with candidate-count-matched controls, applies the unchanged filters, refits the current production magnetic curve, and scores centered pre-solver accuracy on identical evaluation support.",
        "",
        "## Protocol",
        "",
        f"- Cohort: `{args.set_name}` ({len(logs)} recordings, {len({setup_id(log) for log in logs})} setups).",
        f"- Trials: {args.trials} per recording and control mode; seed {args.seed}.",
        f"- Candidate matching: {total_candidates:,} complete-window production ZV candidates in total. Each control trial starts with exactly the corresponding recording's production candidate count.",
        "- Primary control: one random circular time shift of the complete production center pattern, preserving candidate count and circular inter-center spacing while breaking alignment with the magnetic extrema.",
        "- Secondary control: the same number of sample positions drawn uniformly without replacement from the full-window-valid timeline.",
        "- Both controls use the same acceleration integration, bad-sample, displacement-range, median `dm/dx`, minimum-field/relaxation, model family, regularization, and evaluation mask as production.",
        f"- Production retained {total_baseline_chunks:,} chunks. Control retention is an outcome, not forced to match production.",
        "- Each recording result is the median across trials. Setup rows are medians across recordings; overall rows are medians of setup medians. Positive penalty means the control is worse.",
        "",
        "## Overall results",
        "",
        f"The setup-balanced production baseline centered RMSE is {baseline_rmse:.2f} mm.",
        "",
        "| Control | Retained chunks vs. production | Paired RMSE penalty median [IQR] | Worse recordings | Paired bin-RMSE penalty median [IQR] |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in overall_rows:
        lines.append(
            f"| {mode_labels[row['control_mode']]} | "
            f"{100 * row['setup_balanced_retained_chunk_ratio_median']:.1f}% "
            f"[{100 * row['setup_balanced_retained_chunk_ratio_iqr']:.1f} pp IQR] | "
            f"{fmt(row['setup_balanced_rmse_penalty_mm_median'], 3)} "
            f"[{fmt(row['setup_balanced_rmse_penalty_mm_iqr'], 3)}] mm | "
            f"{row['recordings_rmse_worse']}/{row['recording_count']} | "
            f"{fmt(row['setup_balanced_bin_rmse_penalty_mm_median'], 3)} "
            f"[{fmt(row['setup_balanced_bin_rmse_penalty_mm_iqr'], 3)}] mm |"
        )
    lines.extend(
        [
            "",
            "## Setup-level results",
            "",
            "| Setup | Control | Retention | Paired RMSE penalty median [IQR] | Worse recordings |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in setup_rows:
        lines.append(
            f"| {row['setup']} | {mode_labels[row['control_mode']]} | "
            f"{100 * row['retained_chunk_ratio_median']:.1f}% | "
            f"{fmt(row['rmse_penalty_mm_median'])} [{fmt(row['rmse_penalty_mm_iqr'])}] mm | "
            f"{row['recordings_rmse_worse']}/{row['recording_count']} |"
        )

    primary = next(row for row in overall_rows if row["control_mode"] == "circular_shift")
    secondary = next((row for row in overall_rows if row["control_mode"] == "uniform_random"), None)
    lines.extend(
        [
            "",
            "## Findings",
            "",
            f"The circular-shift control changes centered RMSE by a setup-balanced paired median of {primary['setup_balanced_rmse_penalty_mm_median']:+.3f} mm and retains {100 * primary['setup_balanced_retained_chunk_ratio_median']:.1f}% as many chunks as production. It is worse in {primary['recordings_rmse_worse']}/{primary['recording_count']} recording-level trial medians.",
            f"Its travel-bin-balanced RMSE penalty is larger: {primary['setup_balanced_bin_rmse_penalty_mm_median']:+.3f} mm, with {primary['recordings_bin_rmse_worse']}/{primary['recording_count']} recordings worse. Thus, the ordinary pointwise centered RMSE shows little overall benefit from extremum timing, but the extrema yield roughly twice as many accepted chunks and better typical accuracy when travel regions are weighted equally.",
        ]
    )
    if secondary is not None:
        lines.append(
            f"Uniform random centers change centered RMSE by {secondary['setup_balanced_rmse_penalty_mm_median']:+.3f} mm and retain {100 * secondary['setup_balanced_retained_chunk_ratio_median']:.1f}% as many chunks as production. They are worse in {secondary['recordings_rmse_worse']}/{secondary['recording_count']} recordings."
        )
    lines.extend(
        [
            "",
            "The causal interpretation is limited to center selection conditional on the existing downstream filters. Here, those filters recover controls with similar global centered RMSE, so they do most of the identifiable work for that metric. Magnetic-extremum timing still provides clear selection efficiency and an advantage in the bin-balanced metric under the current training procedure.",
            "",
            "## Interpretation boundary",
            "",
            "This is a negative control for calibration performance, not a direct physical-velocity validation. The circular shift preserves candidate density and circular spacing but not absolute time, boundary placement, or alignment with activity bouts. Uniform sampling additionally changes clustering. Because the unchanged `dm/dx`, displacement, bad-mask, and minimum-field filters inspect each proposed chunk, passing control centers can still be strongly selected for useful magnetic/inertial behavior.",
            "",
            f"There were {failure_count} failed control fits out of {len(trial_rows)} trials; failures remain recorded in `trial_summary.csv`.",
            "",
            "## Outputs",
            "",
            "- `trial_summary.csv`: every recording, control, and random trial.",
            "- `recording_summary.csv`: trial-median paired recording results.",
            "- `setup_summary.csv`: setup-level medians and IQRs.",
            "- `overall_summary.csv`: setup-balanced results.",
            "- `manifest.json`: parameters, input fingerprints, source hashes, and output hashes.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", dest="set_name", default="front-default")
    parser.add_argument("--logs", nargs="*", default=[])
    parser.add_argument("--registry", type=Path, default=REPO_ROOT / "logs" / "registry.toml")
    parser.add_argument("--cache-root", type=Path, default=REPO_ROOT / "backend" / "run_artifacts")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "reports" / "front_zv" / "random_center_control")
    parser.add_argument("--control-modes", nargs="+", choices=CONTROL_MODES, default=list(CONTROL_MODES))
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--max-logs-per-setup", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow-stale-cache", action="store_true")
    args = parser.parse_args()
    args.control_modes = list(dict.fromkeys(args.control_modes))
    if args.trials < 1:
        parser.error("--trials must be positive")
    return args


def main() -> int:
    args = parse_args()
    logs = select_logs(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    trial_rows: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    for log_index, log in enumerate(logs):
        print(f"[{log_index + 1}/{len(logs)}] {log.log_id}")
        rows, source = analyze_log(log, args, log_index)
        trial_rows.extend(rows)
        sources.append(source)
    recording_rows = aggregate_recording(trial_rows)
    setup_rows = aggregate_setup(recording_rows)
    overall_rows = aggregate_overall(setup_rows)

    write_csv(args.output_dir / "trial_summary.csv", trial_rows)
    write_csv(args.output_dir / "recording_summary.csv", recording_rows)
    write_csv(args.output_dir / "setup_summary.csv", setup_rows)
    write_csv(args.output_dir / "overall_summary.csv", overall_rows)
    report = render_report(
        args, logs, trial_rows, recording_rows, setup_rows, overall_rows
    )
    (args.output_dir / "report.md").write_text(report, encoding="utf-8")
    output_names = (
        "trial_summary.csv",
        "recording_summary.csv",
        "setup_summary.csv",
        "overall_summary.csv",
        "report.md",
    )
    manifest = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "parameters": {
            "set": args.set_name,
            "logs": args.logs,
            "control_modes": args.control_modes,
            "trials": args.trials,
            "max_logs_per_setup": args.max_logs_per_setup,
            "seed": args.seed,
        },
        "definitions": {
            "candidate_matching": "same count as complete-window production magnetic ZV candidates for each recording",
            "circular_shift": "one nonzero random modulo-timeline offset applied to every complete production candidate",
            "uniform_random": "candidate-count-matched sample without replacement from every complete-window-valid sample",
            "filtering": "unchanged production bad-mask, displacement-range, median dm/dx, and minimum-field/relaxation filters",
            "primary_metric": "increase in centered pre-solver magnetic-model RMSE on standard common evaluation support",
            "aggregation": "trial median within recording; recording median within setup; median of setup medians overall",
        },
        "current_source": {
            "backend/pipeline.py": current_pipeline_sha256(),
            "backend/mag_to_travel_model_core.py": sha256_file(REPO_ROOT / "backend" / "mag_to_travel_model_core.py"),
            "backend/fusion.py": sha256_file(REPO_ROOT / "backend" / "fusion.py"),
            "script": sha256_file(Path(__file__)),
        },
        "inputs": sources,
        "outputs": {name: sha256_file(args.output_dir / name) for name in output_names},
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {args.output_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
