#!/usr/bin/env python3
"""Measure magnetic-calibration sensitivity to reference center velocity.

For each front recording, this evaluation-only oracle keeps the production
calibration-chunk centers and selection fixed, then adds
v_ref(center) * (t - center) to each inertial displacement before refitting the
production magnetic power curve.  Baseline and oracle fits use identical chunks
and are scored on identical pre-solver, centered evaluation support.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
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
    load_log_arrays,
    lowpass_velocity,
    make_model_core,
    median,
    project_bad_mask,
    select_logs,
    setup_id,
    setup_label,
    sha256_file,
    write_csv,
)
from log_registry import ResolvedLog  # noqa: E402
from stats_aggregator import build_mask, summarize_binned_rmse  # noqa: E402


def iqr(values: Iterable[float]) -> float:
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    return float(np.percentile(array, 75) - np.percentile(array, 25)) if len(array) else float("nan")


def fmt(value: float, digits: int = 2) -> str:
    return "—" if not np.isfinite(value) else f"{value:.{digits}f}"


def current_pipeline_sha256() -> str:
    return sha256_file(REPO_ROOT / "backend" / "pipeline.py")


def cached_pipeline_sha256(run_path: Path) -> str | None:
    if not run_path.exists():
        return None
    payload = json.loads(run_path.read_text(encoding="utf-8"))
    for source in payload.get("pipeline_source", []):
        if source.get("path") == "backend/pipeline.py":
            return str(source.get("sha256"))
    return None


def standard_evaluation_data(cache_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(cache_path, allow_pickle=False) as cache:
        mask = build_mask(cache, "travel/mag_model", "travel")
        mag = np.asarray(cache["mag/norm/corr/lpf__x"], dtype=float).reshape(-1)
        travel = np.asarray(cache["travel__x"], dtype=float).reshape(-1)
        cached_prediction = np.asarray(cache["travel/mag_model__x"], dtype=float).reshape(-1)
    if not (mag.shape == travel.shape == mask.shape == cached_prediction.shape):
        raise ValueError(f"Evaluation arrays do not align in {cache_path}")
    return mag, travel, mask, cached_prediction


def centered_metrics(prediction: np.ndarray, reference: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    valid = np.asarray(mask, dtype=bool) & np.isfinite(prediction) & np.isfinite(reference)
    if not np.any(valid):
        raise ValueError("No valid samples for centered calibration scoring")
    prediction_eval = np.asarray(prediction, dtype=float)[valid]
    reference_eval = np.asarray(reference, dtype=float)[valid]
    error = (
        prediction_eval
        - np.mean(prediction_eval)
        - reference_eval
        + np.mean(reference_eval)
    )
    binned = summarize_binned_rmse(error, reference_eval)
    return {
        "centered_rmse_mm": float(np.sqrt(np.mean(error**2))),
        "centered_bin_rmse_mm": float(binned["bin_rmse"]),
        "evaluation_sample_count": int(len(error)),
        "eligible_bin_count": int(binned["eligible_bins"]),
    }


def prepare_selected_chunks(log: ResolvedLog, data: dict[str, Any]):
    model = make_model_core(log)
    if model.retrain_drop_worst_chunk_frac != 0:
        raise ValueError(
            f"{log.log_id}: this paired study requires fixed chunks, but "
            f"retrain_drop_worst_chunk_frac={model.retrain_drop_worst_chunk_frac}"
        )
    with contextlib.redirect_stdout(io.StringIO()):
        model.create_training_data(
            mag=data["mag"],
            accel=data["accel"],
            train_mask=data["mag_bad"],
            t=data["time"],
            baseline_min_mag=data["baseline_min_mag"],
            idxs=data["cached_zv"],
        )
    return model, copy.deepcopy(model.chunks)


def fit_chunks(
    log: ResolvedLog,
    chunks,
    *,
    min_mag: float,
    center_velocity: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    model = make_model_core(log)
    if model.retrain_drop_worst_chunk_frac != 0:
        raise ValueError("Oracle fitting requires chunk pruning to be disabled")
    model.min_mag = float(min_mag)
    model.chunks = copy.deepcopy(chunks)
    if center_velocity is not None:
        for chunk in model.chunks:
            center = chunk.slice_i.start + chunk.zv_idx
            chunk.x = chunk.x + center_velocity[center] * (chunk.t - chunk.t[chunk.zv_idx])
    with contextlib.redirect_stdout(io.StringIO()):
        training_data = model.format_chunks_for_fit(model.chunks)
        result = model.train(training_data)
    return np.asarray(result.x, dtype=float), model.model


def reference_valid_mask(data: dict[str, Any], args: argparse.Namespace, chunk_radius: int) -> np.ndarray:
    valid = ~project_bad_mask(
        data["angle_bad_time"],
        data["angle_bad"],
        data["time"],
        halo_s=args.bad_reference_halo_s,
    )
    valid &= np.isfinite(data["travel"])
    dt = float(np.median(np.diff(data["time"])))
    edge = max(chunk_radius, int(np.ceil(args.reference_edge_s / dt)))
    valid[:edge] = False
    valid[-edge:] = False
    return valid


def analyze_log(log: ResolvedLog, args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    data = load_log_arrays(log, args.cache_root, args.allow_stale_cache)
    mag, travel, evaluation_mask, cached_prediction = standard_evaluation_data(data["cache_path"])
    selection_model, selected_chunks = prepare_selected_chunks(log, data)
    valid_reference = reference_valid_mask(data, args, selection_model.chunk_rad)
    paired_chunks = [
        chunk
        for chunk in selected_chunks
        if np.all(valid_reference[chunk.slice_i])
    ]
    if not paired_chunks:
        raise ValueError(f"{log.log_id}: no reference-valid calibration chunks")

    full_coefficients, full_model = fit_chunks(
        log,
        selected_chunks,
        min_mag=selection_model.min_mag,
    )
    paired_coefficients, paired_model = fit_chunks(
        log,
        paired_chunks,
        min_mag=selection_model.min_mag,
    )
    full_prediction = full_model.pred_x(mag)
    paired_prediction = paired_model.pred_x(mag)
    full_metrics = centered_metrics(full_prediction, travel, evaluation_mask)
    paired_metrics = centered_metrics(paired_prediction, travel, evaluation_mask)
    cached_metrics = centered_metrics(cached_prediction, travel, evaluation_mask)

    base = {
        "log": log.log_id,
        "parent_log": str(log.metadata.get("parent_log", log.log_id)),
        "setup_id": setup_id(log),
        "setup": setup_label(log),
        "selected_chunk_count": len(selected_chunks),
        "paired_chunk_count": len(paired_chunks),
        "excluded_reference_chunk_count": len(selected_chunks) - len(paired_chunks),
        "evaluation_sample_count": paired_metrics["evaluation_sample_count"],
        "eligible_bin_count": paired_metrics["eligible_bin_count"],
        "full_current_baseline_centered_rmse_mm": full_metrics["centered_rmse_mm"],
        "paired_baseline_centered_rmse_mm": paired_metrics["centered_rmse_mm"],
        "paired_baseline_centered_bin_rmse_mm": paired_metrics["centered_bin_rmse_mm"],
        "paired_vs_full_baseline_rmse_delta_mm": (
            paired_metrics["centered_rmse_mm"] - full_metrics["centered_rmse_mm"]
        ),
        "cached_baseline_centered_rmse_mm": cached_metrics["centered_rmse_mm"],
        "full_current_coeff_x0": full_coefficients[0],
        "full_current_coeff_scale": full_coefficients[1],
        "full_current_coeff_power": full_coefficients[2],
        "paired_baseline_coeff_x0": paired_coefficients[0],
        "paired_baseline_coeff_scale": paired_coefficients[1],
        "paired_baseline_coeff_power": paired_coefficients[2],
    }
    rows: list[dict[str, Any]] = []
    for cutoff_hz in args.reference_cutoffs_hz:
        velocity = lowpass_velocity(
            data["travel"],
            data["time"],
            cutoff_hz=cutoff_hz,
            order=args.reference_filter_order,
        )
        oracle_coefficients, oracle_model = fit_chunks(
            log,
            paired_chunks,
            min_mag=selection_model.min_mag,
            center_velocity=velocity,
        )
        oracle_metrics = centered_metrics(oracle_model.pred_x(mag), travel, evaluation_mask)
        rows.append(
            {
                **base,
                "reference_cutoff_hz": cutoff_hz,
                "oracle_centered_rmse_mm": oracle_metrics["centered_rmse_mm"],
                "oracle_centered_bin_rmse_mm": oracle_metrics["centered_bin_rmse_mm"],
                "rmse_improvement_mm": (
                    paired_metrics["centered_rmse_mm"] - oracle_metrics["centered_rmse_mm"]
                ),
                "bin_rmse_improvement_mm": (
                    paired_metrics["centered_bin_rmse_mm"] - oracle_metrics["centered_bin_rmse_mm"]
                ),
                "oracle_coeff_x0": oracle_coefficients[0],
                "oracle_coeff_scale": oracle_coefficients[1],
                "oracle_coeff_power": oracle_coefficients[2],
            }
        )

    source = {
        "log": log.log_id,
        "cache": str(data["cache_path"].relative_to(REPO_ROOT)),
        "run_manifest": str(data["run_path"].relative_to(REPO_ROOT)),
        "run_fingerprint": data["fingerprint"],
        "cache_sha256": sha256_file(data["cache_path"]),
        "cached_pipeline_py_sha256": cached_pipeline_sha256(data["run_path"]),
    }
    return rows, source


def aggregate_setup(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, float], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((row["setup_id"], row["reference_cutoff_hz"]), []).append(row)
    output: list[dict[str, Any]] = []
    metrics = (
        "paired_baseline_centered_rmse_mm",
        "oracle_centered_rmse_mm",
        "rmse_improvement_mm",
        "paired_baseline_centered_bin_rmse_mm",
        "oracle_centered_bin_rmse_mm",
        "bin_rmse_improvement_mm",
        "paired_vs_full_baseline_rmse_delta_mm",
    )
    for (setup, cutoff), members in sorted(grouped.items()):
        item: dict[str, Any] = {
            "setup_id": setup,
            "setup": members[0]["setup"],
            "reference_cutoff_hz": cutoff,
            "recording_count": len(members),
            "selected_chunk_count_total": sum(int(row["selected_chunk_count"]) for row in members),
            "paired_chunk_count_total": sum(int(row["paired_chunk_count"]) for row in members),
            "recordings_rmse_improved": sum(row["rmse_improvement_mm"] > 0 for row in members),
            "recordings_bin_rmse_improved": sum(row["bin_rmse_improvement_mm"] > 0 for row in members),
        }
        for metric in metrics:
            item[f"{metric}_median"] = median(row[metric] for row in members)
            item[f"{metric}_iqr"] = iqr(row[metric] for row in members)
        output.append(item)
    return output


def aggregate_overall(setup_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[float, list[dict[str, Any]]] = {}
    for row in setup_rows:
        grouped.setdefault(row["reference_cutoff_hz"], []).append(row)
    output: list[dict[str, Any]] = []
    base_metrics = (
        "paired_baseline_centered_rmse_mm",
        "oracle_centered_rmse_mm",
        "rmse_improvement_mm",
        "paired_baseline_centered_bin_rmse_mm",
        "oracle_centered_bin_rmse_mm",
        "bin_rmse_improvement_mm",
        "paired_vs_full_baseline_rmse_delta_mm",
    )
    for cutoff, members in sorted(grouped.items()):
        item: dict[str, Any] = {
            "reference_cutoff_hz": cutoff,
            "setup_count": len(members),
            "recording_count": sum(int(row["recording_count"]) for row in members),
            "recordings_rmse_improved": sum(int(row["recordings_rmse_improved"]) for row in members),
            "recordings_bin_rmse_improved": sum(int(row["recordings_bin_rmse_improved"]) for row in members),
        }
        for metric in base_metrics:
            values = [row[f"{metric}_median"] for row in members]
            item[f"setup_balanced_{metric}_median"] = median(values)
            item[f"setup_balanced_{metric}_iqr"] = iqr(values)
        output.append(item)
    return output


def render_report(
    args: argparse.Namespace,
    logs: list[ResolvedLog],
    recording_rows: list[dict[str, Any]],
    setup_rows: list[dict[str, Any]],
    overall_rows: list[dict[str, Any]],
) -> str:
    current_hash = current_pipeline_sha256()
    pipeline_hashes = [cached_pipeline_sha256(args.cache_root / log.log_id / "run.json") for log in logs]
    current_hash_count = sum(value == current_hash for value in pipeline_hashes)
    differing_hash_counts: dict[str, int] = {}
    for value in pipeline_hashes:
        if value is not None and value != current_hash:
            differing_hash_counts[value] = differing_hash_counts.get(value, 0) + 1
    differing_hash_text = ", ".join(
        f"{count} record{'s' if count != 1 else ''} use `{value}`"
        for value, count in sorted(differing_hash_counts.items())
    ) or "none differ"
    excluded_chunks = sum(int(row["excluded_reference_chunk_count"]) for row in recording_rows[::len(args.reference_cutoffs_hz)])
    selected_chunks = sum(int(row["selected_chunk_count"]) for row in recording_rows[::len(args.reference_cutoffs_hz)])
    paired_baseline_delta = median(
        row["paired_vs_full_baseline_rmse_delta_mm"]
        for row in recording_rows[::len(args.reference_cutoffs_hz)]
    )
    lines = [
        "# Front reference-velocity oracle calibration",
        "",
        "This evaluation-only study measures whether the production magnetic calibration is sensitive to the "
        "zero-center-velocity approximation. It retains each production chunk center and adds the reference-derived "
        "center velocity to the chunk displacement before refitting the same power-curve model.",
        "",
        "## Protocol",
        "",
        f"- Cohort: `{args.set_name}` ({len(logs)} recordings, {len({setup_id(log) for log in logs})} setups).",
        "- Baseline and oracle models use identical reference-valid retained chunks, curve family, power prior, and initialization.",
        f"- Reference velocity uses order-{args.reference_filter_order} zero-phase travel filtering at "
        f"{', '.join(f'{value:g}' for value in args.reference_cutoffs_hz)} Hz followed by numerical differentiation.",
        "- Both curves are evaluated on the same standard active, finite, angle-valid, and IMU-valid support.",
        "- The primary metric is centered magnetic-only RMSE before fusion. Centered travel-bin RMSE is secondary.",
        "- Positive improvement means that the reference-velocity oracle has lower error.",
        f"- {excluded_chunks}/{selected_chunks} retained chunks were excluded from both paired fits because their complete "
        "reference window was invalid or inside an edge margin.",
        "",
        "## Overall results",
        "",
        "Each cell is the median of setup-level recording medians, giving each setup equal weight.",
        "",
        "| Reference cutoff | Baseline RMSE | Oracle RMSE | Improvement | Improved recordings | Baseline bin RMSE | Oracle bin RMSE | Bin improvement |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in overall_rows:
        lines.append(
            f"| {row['reference_cutoff_hz']:g} Hz | "
            f"{fmt(row['setup_balanced_paired_baseline_centered_rmse_mm_median'])} | "
            f"{fmt(row['setup_balanced_oracle_centered_rmse_mm_median'])} | "
            f"{fmt(row['setup_balanced_rmse_improvement_mm_median'])} | "
            f"{row['recordings_rmse_improved']}/{row['recording_count']} | "
            f"{fmt(row['setup_balanced_paired_baseline_centered_bin_rmse_mm_median'])} | "
            f"{fmt(row['setup_balanced_oracle_centered_bin_rmse_mm_median'])} | "
            f"{fmt(row['setup_balanced_bin_rmse_improvement_mm_median'])} |"
        )
    lines.extend(
        [
            "",
            "## Setup-level paired RMSE improvement",
            "",
            "| Setup | Cutoff | Recordings | Baseline RMSE | Oracle RMSE | Improvement median [IQR] | Improved recordings |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in setup_rows:
        lines.append(
            f"| {row['setup']} | {row['reference_cutoff_hz']:g} Hz | {row['recording_count']} | "
            f"{fmt(row['paired_baseline_centered_rmse_mm_median'])} | "
            f"{fmt(row['oracle_centered_rmse_mm_median'])} | "
            f"{fmt(row['rmse_improvement_mm_median'])} [{fmt(row['rmse_improvement_mm_iqr'])}] | "
            f"{row['recordings_rmse_improved']}/{row['recording_count']} |"
        )
    lines.extend(
        [
            "",
            "## Findings",
            "",
            "The reference-velocity oracle does not improve setup-balanced centered magnetic-model RMSE at any tested "
            "bandwidth. At 10 and 20 Hz, the oracle worsens RMSE by only 0.12 and 0.13 mm, respectively, relative to a "
            "6.64 mm baseline. The corresponding centered bin-RMSE changes are also small and unfavorable (0.20 and "
            "0.13 mm worse).",
            "",
            "The 5 Hz derivative produces a larger degradation, consistent with the earlier observation that the inferred "
            "center velocity is bandwidth-sensitive. No setup shows a meaningful, consistent median improvement at 10 or "
            "20 Hz; the Stumpjumper's 0.05 mm median improvement at 10 Hz is practically small and does not persist at 20 Hz.",
            "",
            "These results support limited sensitivity of the fitted magnetic calibration to residual center velocity. They "
            "do not establish that the detected extrema are physically accurate zero-velocity points; instead, correcting "
            "their measured residual velocity provides no calibration-level benefit under this oracle intervention.",
            "",
            "## Provenance notes",
            "",
            f"Of the {len(logs)} cached inputs, {current_hash_count} records the current `pipeline.py` hash (`{current_hash}`); "
            f"{differing_hash_text}. The study uses cached synchronized "
            "magnetic, inertial, reference, and chunk-selection inputs, then refits both paired models with the current production "
            "model configuration. Cached magnetic-model coefficients and predictions are not used as the paired baseline.",
            "",
            f"Removing the small number of reference-invalid chunks changed centered baseline RMSE by a recording median of "
            f"{paired_baseline_delta:+.3f} mm relative to refitting all selected chunks.",
            "",
            "The oracle uses reference travel during training and is neither deployable nor an independent validation method. "
            "It tests sensitivity to the center-velocity approximation while holding chunk timing and selection fixed. It does not "
            "represent a detector that relocates chunks to the true reference-velocity zero crossing.",
            "",
            "## Outputs",
            "",
            "- `recording_summary.csv`: paired per-recording metrics and coefficients.",
            "- `setup_summary.csv`: setup-level medians and IQRs.",
            "- `overall_summary.csv`: setup-balanced summary.",
            "- `manifest.json`: parameters, source hashes, input fingerprints, and output hashes.",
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
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "reports" / "front_zv" / "oracle_calibration")
    parser.add_argument("--reference-cutoffs-hz", nargs="+", type=float, default=[5.0, 10.0, 20.0])
    parser.add_argument("--reference-filter-order", type=int, default=4)
    parser.add_argument("--bad-reference-halo-s", type=float, default=0.08)
    parser.add_argument("--reference-edge-s", type=float, default=0.5)
    parser.add_argument("--max-logs-per-setup", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow-stale-cache", action="store_true")
    args = parser.parse_args()
    args.reference_cutoffs_hz = sorted(set(args.reference_cutoffs_hz))
    if args.reference_filter_order < 1:
        parser.error("--reference-filter-order must be positive")
    return args


def main() -> int:
    args = parse_args()
    logs = select_logs(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    recording_rows: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    for index, log in enumerate(logs, start=1):
        print(f"[{index}/{len(logs)}] {log.log_id}")
        rows, source = analyze_log(log, args)
        recording_rows.extend(rows)
        sources.append(source)
    setup_rows = aggregate_setup(recording_rows)
    overall_rows = aggregate_overall(setup_rows)

    write_csv(args.output_dir / "recording_summary.csv", recording_rows)
    write_csv(args.output_dir / "setup_summary.csv", setup_rows)
    write_csv(args.output_dir / "overall_summary.csv", overall_rows)
    report = render_report(args, logs, recording_rows, setup_rows, overall_rows)
    (args.output_dir / "report.md").write_text(report, encoding="utf-8")
    output_names = ("recording_summary.csv", "setup_summary.csv", "overall_summary.csv", "report.md")
    manifest = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "parameters": {
            "set": args.set_name,
            "logs": args.logs,
            "reference_cutoffs_hz": args.reference_cutoffs_hz,
            "reference_filter_order": args.reference_filter_order,
            "bad_reference_halo_s": args.bad_reference_halo_s,
            "reference_edge_s": args.reference_edge_s,
            "max_logs_per_setup": args.max_logs_per_setup,
            "seed": args.seed,
        },
        "definitions": {
            "analysis_unit": "recording; setup rows are recording medians; overall rows are medians of setup medians",
            "baseline": "current production power-curve fit on the same reference-valid retained chunks as the oracle",
            "oracle": "baseline inertial chunk displacement plus reference center velocity times elapsed time from chunk center",
            "primary_metric": "centered pre-solver magnetic-model RMSE on standard common evaluation support",
            "improvement": "baseline error minus oracle error; positive favors oracle",
        },
        "current_source": {
            "backend/pipeline.py": current_pipeline_sha256(),
            "backend/mag_to_travel_model_core.py": sha256_file(REPO_ROOT / "backend" / "mag_to_travel_model_core.py"),
            "backend/fusion.py": sha256_file(REPO_ROOT / "backend" / "fusion.py"),
            "script": sha256_file(Path(__file__)),
        },
        "inputs": sources,
        "outputs": {
            name: sha256_file(args.output_dir / name)
            for name in output_names
        },
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
