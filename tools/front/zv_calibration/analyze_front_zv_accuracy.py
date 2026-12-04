#!/usr/bin/env python3
"""Audit front magnetic zero-velocity anchors against reference travel.

The production pipeline infers zero suspension velocity at filtered extrema of
the magnetic scalar.  This evaluation-only study measures reference velocity at
three successive selection stages and translates the residual velocity into the
maximum displacement error it would induce over the corresponding calibration
chunk.  Reference travel is never used to select extrema or chunks.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
from dataclasses import fields
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any, Iterable

import numpy as np
from scipy.signal import butter, sosfiltfilt


REPO_ROOT = Path(__file__).resolve().parents[3]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from classes.log_config import get_log_config_hash  # noqa: E402
from evaluation_baselines import project_bad_mask  # noqa: E402
from log_registry import ResolvedLog, load_registry  # noqa: E402
from mag_to_travel_model_core import MagToTravelModelCore  # noqa: E402


STAGES = ("all_extrema", "filtered_zv", "retained_chunk")
STAGE_LABELS = {
    "all_extrema": "All extrema",
    "filtered_zv": "Filtered ZV",
    "retained_chunk": "Retained chunks",
}
CORRECTION_LABELS = {
    "current": "Current zero-velocity anchor",
    "reference_velocity": "Add reference center velocity",
    "oracle_linear": "Oracle linear correction",
}


def flatten(value: np.ndarray, *, dtype: Any = float) -> np.ndarray:
    return np.asarray(value, dtype=dtype).reshape(-1)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolved_step_config(log: ResolvedLog, step_name: str, step_type: str) -> dict[str, Any]:
    config = log.processing_config
    result: dict[str, Any] = {}
    type_config = config.get("step_types", {}).get(step_type, {})
    step_config = config.get("steps", {}).get(step_name, {})
    if isinstance(type_config, dict):
        result.update(type_config)
    if isinstance(step_config, dict):
        result.update(step_config)
    return result


def make_model_core(log: ResolvedLog) -> MagToTravelModelCore:
    allowed = {field.name for field in fields(MagToTravelModelCore) if field.init}
    overrides = resolved_step_config(log, "mag_to_travel_model", "GetMagToTravelModel")
    unknown = sorted(set(overrides) - allowed - {
        "ref_zero_percentile",
        "ref_neg_fallback_max_pct",
        "ref_fallback_accel_quantile",
        "ref_max_offset_delta_mm",
        "ref_max_out_of_range_pct",
        "ref_min_travel_mm",
        "ref_max_travel_mm",
        "provided_calibration",
    })
    if unknown:
        raise ValueError(f"{log.log_id}: unsupported magnetic-model settings: {unknown}")
    return MagToTravelModelCore(**{key: value for key, value in overrides.items() if key in allowed})


def local_extrema(signal: np.ndarray) -> np.ndarray:
    maxima = (np.diff(np.sign(np.diff(signal))) < 0).nonzero()[0] + 1
    minima = (np.diff(np.sign(np.diff(signal))) > 0).nonzero()[0] + 1
    return np.sort(np.concatenate((maxima, minima))).astype(int)


def filter_extrema(signal: np.ndarray, extrema: np.ndarray, *, min_dt: int, min_dm: float) -> np.ndarray:
    retained: list[int] = []
    for position in range(1, len(extrema) - 1):
        index = int(extrema[position])
        neighbors = extrema[[position - 1, position + 1]]
        if np.min(np.abs(neighbors - index)) < min_dt:
            continue
        if np.min(np.abs(signal[neighbors] - signal[index])) < min_dm:
            continue
        retained.append(index)
    return np.asarray(retained, dtype=int)


def complete_chunk_points(points: np.ndarray, *, sample_count: int, chunk_radius: int) -> np.ndarray:
    points = np.unique(np.asarray(points, dtype=int))
    return points[(points >= chunk_radius) & (points + chunk_radius < sample_count)]


def lowpass_velocity(travel_mm: np.ndarray, time_s: np.ndarray, *, cutoff_hz: float, order: int) -> np.ndarray:
    if len(time_s) < 8 or np.any(~np.isfinite(time_s)) or np.any(np.diff(time_s) <= 0):
        raise ValueError("Reference timeline must be finite, increasing, and contain at least eight samples")
    if np.any(~np.isfinite(travel_mm)):
        raise ValueError("Reference travel contains non-finite samples")
    dt = float(np.median(np.diff(time_s)))
    fs_hz = 1.0 / dt
    if not 0 < cutoff_hz < fs_hz / 2:
        raise ValueError(f"Reference cutoff {cutoff_hz:g} Hz is invalid for {fs_hz:g} Hz data")
    filtered = sosfiltfilt(
        butter(order, cutoff_hz, btype="lowpass", fs=fs_hz, output="sos"),
        travel_mm,
    )
    return np.gradient(filtered, time_s, edge_order=2)


def percentile(values: np.ndarray, q: float) -> float:
    return float(np.percentile(values, q)) if len(values) else float("nan")


def median(values: Iterable[float]) -> float:
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    return float(np.median(array)) if len(array) else float("nan")


def fmt(value: float, digits: int = 1) -> str:
    return "—" if not np.isfinite(value) else f"{value:.{digits}f}"


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def select_logs(args: argparse.Namespace) -> list[ResolvedLog]:
    registry = load_registry(args.registry)
    if args.logs:
        logs = [registry.resolve(log_id) for log_id in args.logs]
        logs = [log for log in logs if log.status == "usable"]
    else:
        logs = registry.select(set_name=args.set_name)
    logs = [log for log in logs if log.pipeline == "front"]
    if not logs:
        raise ValueError("No usable front recordings selected")

    if args.max_logs_per_setup is not None:
        rng = np.random.default_rng(args.seed)
        grouped: dict[str, list[ResolvedLog]] = {}
        for log in logs:
            grouped.setdefault(setup_id(log), []).append(log)
        sampled: list[ResolvedLog] = []
        for setup in sorted(grouped):
            members = sorted(grouped[setup], key=lambda item: item.log_id)
            count = min(args.max_logs_per_setup, len(members))
            indices = np.sort(rng.choice(len(members), size=count, replace=False))
            sampled.extend(members[index] for index in indices)
        logs = sampled
    return sorted(logs, key=lambda item: item.log_id)


def setup_id(log: ResolvedLog) -> str:
    metadata = log.metadata
    return " | ".join(
        (
            str(metadata.get("bike_model", "unknown bike")),
            str(metadata.get("fork_model", "unknown fork")),
            f"pod {metadata.get('pod_version', 'unknown')}",
        )
    )


def setup_label(log: ResolvedLog) -> str:
    return str(log.metadata.get("bike_model", setup_id(log)))


def load_log_arrays(log: ResolvedLog, cache_root: Path, allow_stale_cache: bool) -> dict[str, Any]:
    cache_path = cache_root / log.log_id / "cache" / "all.npz"
    run_path = cache_root / log.log_id / "run.json"
    if not cache_path.exists():
        raise FileNotFoundError(cache_path)
    with np.load(cache_path, allow_pickle=False) as cache:
        required = (
            "mag/norm/corr/lpf__x",
            "mag/norm/corr/lpf__t",
            "accel/lpfhp/proj__x",
            "mag/norm/bad_mask__x",
            "mag_zv_points",
            "mag_baseline",
            "travel__x",
            "travel__t",
            "angle/bad_mask__x",
            "angle/bad_mask__t",
            "__run_fingerprint",
            "__log_config_hash",
        )
        missing = [key for key in required if key not in cache]
        if missing:
            raise KeyError(f"{cache_path}: missing {', '.join(missing)}")
        cached_config_hash = str(cache["__log_config_hash"].item())
        current_config_hash = get_log_config_hash(log.processing_config)
        if cached_config_hash != current_config_hash and not allow_stale_cache:
            raise ValueError(
                f"{log.log_id}: cache config hash differs from the current registry; "
                "rerun the pipeline or pass --allow-stale-cache"
            )
        result = {
            "cache_path": cache_path,
            "run_path": run_path,
            "fingerprint": str(cache["__run_fingerprint"].item()),
            "time": flatten(cache["mag/norm/corr/lpf__t"]),
            "mag": flatten(cache["mag/norm/corr/lpf__x"]),
            "accel": flatten(cache["accel/lpfhp/proj__x"]),
            "mag_bad": flatten(cache["mag/norm/bad_mask__x"], dtype=bool),
            "cached_zv": flatten(cache["mag_zv_points"], dtype=int),
            "baseline_min_mag": float(flatten(cache["mag_baseline"])[0]),
            "travel": flatten(cache["travel__x"]),
            "travel_time": flatten(cache["travel__t"]),
            "angle_bad": flatten(cache["angle/bad_mask__x"], dtype=bool),
            "angle_bad_time": flatten(cache["angle/bad_mask__t"]),
        }
    lengths = {len(result[key]) for key in ("time", "mag", "accel", "mag_bad", "travel", "travel_time")}
    if len(lengths) != 1 or not np.allclose(result["time"], result["travel_time"], atol=1e-9, rtol=0):
        raise ValueError(f"{log.log_id}: cached calibration and reference arrays are not aligned")
    return result


def analyze_log(
    log: ResolvedLog,
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
    list[dict[str, Any]],
    dict[str, Any],
]:
    data = load_log_arrays(log, args.cache_root, args.allow_stale_cache)
    model = make_model_core(log)
    mag = data["mag"]
    time_s = data["time"]

    extrema = local_extrema(mag)
    detector_config = resolved_step_config(log, "find_mag_zv_points", "FindMagZVPoints")
    min_dt = int(detector_config.get("min_dt", 5))
    min_dm = float(detector_config.get("min_dm", 50.0))
    reconstructed_zv = filter_extrema(mag, extrema, min_dt=min_dt, min_dm=min_dm)
    if not np.array_equal(reconstructed_zv, data["cached_zv"]):
        raise ValueError(
            f"{log.log_id}: reconstructed filtered ZV points do not match the production cache "
            f"({len(reconstructed_zv)} versus {len(data['cached_zv'])})"
        )

    with contextlib.redirect_stdout(io.StringIO()):
        model.create_training_data(
            mag=mag,
            accel=data["accel"],
            train_mask=data["mag_bad"],
            t=time_s,
            baseline_min_mag=data["baseline_min_mag"],
            idxs=data["cached_zv"],
        )
    retained = np.asarray([chunk.slice_i.start + chunk.zv_idx for chunk in model.chunks], dtype=int)
    stages = {
        "all_extrema": complete_chunk_points(extrema, sample_count=len(mag), chunk_radius=model.chunk_rad),
        "filtered_zv": complete_chunk_points(data["cached_zv"], sample_count=len(mag), chunk_radius=model.chunk_rad),
        "retained_chunk": complete_chunk_points(retained, sample_count=len(mag), chunk_radius=model.chunk_rad),
    }
    if not set(stages["retained_chunk"]).issubset(set(stages["filtered_zv"])):
        raise ValueError(f"{log.log_id}: retained chunks are not a subset of filtered ZV points")

    reference_bad = project_bad_mask(
        data["angle_bad_time"],
        data["angle_bad"],
        time_s,
        halo_s=args.bad_reference_halo_s,
    )
    edge_margin = max(model.chunk_rad, int(np.ceil(args.reference_edge_s / np.median(np.diff(time_s)))))
    reference_valid = ~reference_bad & np.isfinite(data["travel"])
    reference_valid[:edge_margin] = False
    reference_valid[-edge_margin:] = False

    base = {
        "log": log.log_id,
        "parent_log": str(log.metadata.get("parent_log", log.log_id)),
        "setup_id": setup_id(log),
        "setup": setup_label(log),
    }
    selection = {
        **base,
        "all_extrema_count": len(stages["all_extrema"]),
        "filtered_zv_count": len(stages["filtered_zv"]),
        "retained_chunk_count": len(stages["retained_chunk"]),
        "filtered_fraction_of_extrema": (
            len(stages["filtered_zv"]) / len(stages["all_extrema"]) if len(stages["all_extrema"]) else float("nan")
        ),
        "retained_fraction_of_filtered": (
            len(stages["retained_chunk"]) / len(stages["filtered_zv"]) if len(stages["filtered_zv"]) else float("nan")
        ),
        "chunk_radius_samples": model.chunk_rad,
        "chunk_half_duration_s": max(
            time_s[model.chunk_rad] - time_s[0],
            time_s[2 * model.chunk_rad - 1] - time_s[model.chunk_rad],
        ),
        "min_dt_samples": min_dt,
        "min_dm_mg": min_dm,
    }

    summary_rows: list[dict[str, Any]] = []
    correction_rows: list[dict[str, Any]] = []
    sampled_rows: list[dict[str, Any]] = []
    sampled_by_stage: dict[str, np.ndarray] = {}
    for stage, points in stages.items():
        valid_points = points[reference_valid[points]]
        export_count = min(args.point_export_limit, len(valid_points))
        sampled_by_stage[stage] = (
            np.sort(rng.choice(valid_points, size=export_count, replace=False))
            if export_count < len(valid_points)
            else valid_points
        )

    for cutoff_hz in args.reference_cutoffs_hz:
        velocity = lowpass_velocity(
            data["travel"],
            time_s,
            cutoff_hz=cutoff_hz,
            order=args.reference_filter_order,
        )
        correction_errors: dict[str, list[np.ndarray]] = {
            "current": [],
            "reference_velocity": [],
            "oracle_linear": [],
        }
        reference_center_velocities: list[float] = []
        oracle_center_velocities: list[float] = []
        correction_chunk_count = 0
        for chunk in model.chunks:
            center = chunk.slice_i.start + chunk.zv_idx
            if not np.all(reference_valid[chunk.slice_i]):
                continue
            reference_relative = data["travel"][chunk.slice_i] - data["travel"][center]
            delta_t = chunk.t - chunk.t[chunk.zv_idx]
            noncenter = np.arange(chunk.chunk_len) != chunk.zv_idx
            denominator = float(np.dot(delta_t[noncenter], delta_t[noncenter]))
            if denominator <= 0:
                continue
            oracle_velocity = float(
                np.dot(
                    delta_t[noncenter],
                    (reference_relative - chunk.x)[noncenter],
                )
                / denominator
            )
            predictions = {
                "current": chunk.x,
                "reference_velocity": chunk.x + velocity[center] * delta_t,
                "oracle_linear": chunk.x + oracle_velocity * delta_t,
            }
            for method, prediction in predictions.items():
                correction_errors[method].append(
                    np.abs(prediction - reference_relative)[noncenter]
                )
            reference_center_velocities.append(float(velocity[center]))
            oracle_center_velocities.append(oracle_velocity)
            correction_chunk_count += 1

        if correction_chunk_count:
            reference_values = np.asarray(reference_center_velocities)
            oracle_values = np.asarray(oracle_center_velocities)
            velocity_correlation = (
                float(np.corrcoef(reference_values, oracle_values)[0, 1])
                if np.std(reference_values) > 0 and np.std(oracle_values) > 0
                else float("nan")
            )
            for method in CORRECTION_LABELS:
                errors = np.concatenate(correction_errors[method])
                correction_rows.append(
                    {
                        **base,
                        "reference_cutoff_hz": cutoff_hz,
                        "method": method,
                        "method_label": CORRECTION_LABELS[method],
                        "chunk_count": correction_chunk_count,
                        "error_sample_count": len(errors),
                        "abs_error_p50_mm": percentile(errors, 50),
                        "abs_error_p95_mm": percentile(errors, 95),
                        "error_rmse_mm": float(np.sqrt(np.mean(errors**2))),
                        "reference_oracle_velocity_correlation": velocity_correlation,
                    }
                )
        for stage, points in stages.items():
            valid_points = points[reference_valid[points] & np.isfinite(velocity[points])]
            abs_velocity = np.abs(velocity[valid_points])
            left_dt = time_s[valid_points] - time_s[valid_points - model.chunk_rad]
            right_dt = time_s[valid_points + model.chunk_rad - 1] - time_s[valid_points]
            anchor_error = abs_velocity * np.maximum(left_dt, right_dt)
            summary_rows.append(
                {
                    **base,
                    "reference_cutoff_hz": cutoff_hz,
                    "stage": stage,
                    "stage_label": STAGE_LABELS[stage],
                    "point_count": len(points),
                    "valid_point_count": len(valid_points),
                    "valid_point_fraction": len(valid_points) / len(points) if len(points) else float("nan"),
                    "abs_velocity_median_mm_s": percentile(abs_velocity, 50),
                    "abs_velocity_p95_mm_s": percentile(abs_velocity, 95),
                    "anchor_error_median_mm": percentile(anchor_error, 50),
                    "anchor_error_p95_mm": percentile(anchor_error, 95),
                }
            )
            if cutoff_hz == args.primary_cutoff_hz:
                for index in sampled_by_stage[stage]:
                    half_duration = max(
                        time_s[index] - time_s[index - model.chunk_rad],
                        time_s[index + model.chunk_rad - 1] - time_s[index],
                    )
                    sampled_rows.append(
                        {
                            **base,
                            "stage": stage,
                            "sample_index": int(index),
                            "time_s": float(time_s[index]),
                            "reference_velocity_mm_s": float(velocity[index]),
                            "abs_reference_velocity_mm_s": float(abs(velocity[index])),
                            "chunk_half_duration_s": float(half_duration),
                            "anchor_error_mm": float(abs(velocity[index]) * half_duration),
                        }
                    )

    provenance = {
        "log": log.log_id,
        "cache": str(data["cache_path"].relative_to(REPO_ROOT)),
        "run_manifest": str(data["run_path"].relative_to(REPO_ROOT)),
        "run_fingerprint": data["fingerprint"],
        "cache_sha256": sha256_file(data["cache_path"]),
    }
    return summary_rows, correction_rows, selection, sampled_rows, provenance


def aggregate_setup(recording_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, float, str], list[dict[str, Any]]] = {}
    for row in recording_rows:
        grouped.setdefault((row["setup_id"], row["reference_cutoff_hz"], row["stage"]), []).append(row)
    output: list[dict[str, Any]] = []
    for (setup, cutoff, stage), rows in sorted(grouped.items()):
        output.append(
            {
                "setup_id": setup,
                "setup": rows[0]["setup"],
                "reference_cutoff_hz": cutoff,
                "stage": stage,
                "stage_label": rows[0]["stage_label"],
                "recording_count": len(rows),
                "point_count_total": sum(int(row["point_count"]) for row in rows),
                "valid_point_count_total": sum(int(row["valid_point_count"]) for row in rows),
                "recording_median_point_count": median(row["point_count"] for row in rows),
                "recording_median_valid_fraction": median(row["valid_point_fraction"] for row in rows),
                "recording_median_abs_velocity_median_mm_s": median(
                    row["abs_velocity_median_mm_s"] for row in rows
                ),
                "recording_median_abs_velocity_p95_mm_s": median(
                    row["abs_velocity_p95_mm_s"] for row in rows
                ),
                "recording_median_anchor_error_median_mm": median(
                    row["anchor_error_median_mm"] for row in rows
                ),
                "recording_median_anchor_error_p95_mm": median(
                    row["anchor_error_p95_mm"] for row in rows
                ),
            }
        )
    return output


def aggregate_overall(setup_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[float, str], list[dict[str, Any]]] = {}
    for row in setup_rows:
        grouped.setdefault((row["reference_cutoff_hz"], row["stage"]), []).append(row)
    output: list[dict[str, Any]] = []
    metrics = (
        "recording_median_abs_velocity_median_mm_s",
        "recording_median_abs_velocity_p95_mm_s",
        "recording_median_anchor_error_median_mm",
        "recording_median_anchor_error_p95_mm",
    )
    for (cutoff, stage), rows in sorted(grouped.items()):
        item: dict[str, Any] = {
            "reference_cutoff_hz": cutoff,
            "stage": stage,
            "stage_label": rows[0]["stage_label"],
            "setup_count": len(rows),
            "recording_count": sum(int(row["recording_count"]) for row in rows),
        }
        for metric in metrics:
            item[f"setup_balanced_{metric}"] = median(row[metric] for row in rows)
        output.append(item)
    return output


def aggregate_correction_setup(recording_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, float, str], list[dict[str, Any]]] = {}
    for row in recording_rows:
        grouped.setdefault((row["setup_id"], row["reference_cutoff_hz"], row["method"]), []).append(row)
    output: list[dict[str, Any]] = []
    for (setup, cutoff, method), rows in sorted(grouped.items()):
        output.append(
            {
                "setup_id": setup,
                "setup": rows[0]["setup"],
                "reference_cutoff_hz": cutoff,
                "method": method,
                "method_label": rows[0]["method_label"],
                "recording_count": len(rows),
                "chunk_count_total": sum(int(row["chunk_count"]) for row in rows),
                "recording_median_abs_error_p50_mm": median(row["abs_error_p50_mm"] for row in rows),
                "recording_median_abs_error_p95_mm": median(row["abs_error_p95_mm"] for row in rows),
                "recording_median_error_rmse_mm": median(row["error_rmse_mm"] for row in rows),
                "recording_median_reference_oracle_velocity_correlation": median(
                    row["reference_oracle_velocity_correlation"] for row in rows
                ),
            }
        )
    return output


def aggregate_correction_overall(setup_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[float, str], list[dict[str, Any]]] = {}
    for row in setup_rows:
        grouped.setdefault((row["reference_cutoff_hz"], row["method"]), []).append(row)
    output: list[dict[str, Any]] = []
    metrics = (
        "recording_median_abs_error_p50_mm",
        "recording_median_abs_error_p95_mm",
        "recording_median_error_rmse_mm",
        "recording_median_reference_oracle_velocity_correlation",
    )
    for (cutoff, method), rows in sorted(grouped.items()):
        item: dict[str, Any] = {
            "reference_cutoff_hz": cutoff,
            "method": method,
            "method_label": rows[0]["method_label"],
            "setup_count": len(rows),
            "recording_count": sum(int(row["recording_count"]) for row in rows),
        }
        for metric in metrics:
            item[f"setup_balanced_{metric}"] = median(row[metric] for row in rows)
        output.append(item)
    return output


def aggregate_selection(selection_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in selection_rows:
        grouped.setdefault(row["setup_id"], []).append(row)
    output: list[dict[str, Any]] = []
    for setup, rows in sorted(grouped.items()):
        output.append(
            {
                "setup_id": setup,
                "setup": rows[0]["setup"],
                "recording_count": len(rows),
                "all_extrema_count_total": sum(row["all_extrema_count"] for row in rows),
                "filtered_zv_count_total": sum(row["filtered_zv_count"] for row in rows),
                "retained_chunk_count_total": sum(row["retained_chunk_count"] for row in rows),
                "recording_median_filtered_fraction_of_extrema": median(
                    row["filtered_fraction_of_extrema"] for row in rows
                ),
                "recording_median_retained_fraction_of_filtered": median(
                    row["retained_fraction_of_filtered"] for row in rows
                ),
            }
        )
    return output


def render_report(
    args: argparse.Namespace,
    logs: list[ResolvedLog],
    recording_rows: list[dict[str, Any]],
    setup_rows: list[dict[str, Any]],
    overall_rows: list[dict[str, Any]],
    selection_setup: list[dict[str, Any]],
    correction_overall: list[dict[str, Any]],
) -> str:
    primary = [row for row in setup_rows if row["reference_cutoff_hz"] == args.primary_cutoff_hz]
    overall_primary = {
        row["stage"]: row
        for row in overall_rows
        if row["reference_cutoff_hz"] == args.primary_cutoff_hz
    }
    retained_primary = overall_primary["retained_chunk"]
    filtered_primary = overall_primary["filtered_zv"]
    retained_setup_p95 = [
        row["recording_median_anchor_error_p95_mm"]
        for row in primary
        if row["stage"] == "retained_chunk"
    ]
    retained_sensitivity_p95 = [
        row["setup_balanced_recording_median_anchor_error_p95_mm"]
        for row in overall_rows
        if row["stage"] == "retained_chunk"
    ]
    p95_reduction_pct = 100.0 * (
        1.0
        - retained_primary["setup_balanced_recording_median_anchor_error_p95_mm"]
        / filtered_primary["setup_balanced_recording_median_anchor_error_p95_mm"]
    )
    primary_recordings = {
        (row["log"], row["stage"]): row
        for row in recording_rows
        if row["reference_cutoff_hz"] == args.primary_cutoff_hz
    }
    improved_recordings = sum(
        primary_recordings[(log.log_id, "retained_chunk")]["anchor_error_p95_mm"]
        < primary_recordings[(log.log_id, "filtered_zv")]["anchor_error_p95_mm"]
        for log in logs
    )
    primary_correction = {
        row["method"]: row
        for row in correction_overall
        if row["reference_cutoff_hz"] == args.primary_cutoff_hz
    }
    lines = [
        "# Front magnetic ZV accuracy audit",
        "",
        "This evaluation-only study compares magnetic extrema with synchronized reference-travel velocity. "
        "Reference travel is not used by the production ZV detector or calibration-chunk filters.",
        "",
        "## Protocol",
        "",
        f"- Cohort: `{args.set_name}` ({len(logs)} recordings, {len({setup_id(log) for log in logs})} setups).",
        f"- Primary reference velocity: order-{args.reference_filter_order} zero-phase low-pass filtering at {args.primary_cutoff_hz:g} Hz, followed by numerical differentiation.",
        f"- Sensitivity cutoffs: {', '.join(f'{value:g}' for value in args.reference_cutoffs_hz)} Hz.",
        f"- Invalid reference samples and a {args.bad_reference_halo_s * 1000:g} ms halo are excluded; "
        f"the first and last {args.reference_edge_s:g} s are also excluded.",
        "- `All extrema` contains every local magnetic extremum with a complete production-sized chunk. "
        "`Filtered ZV` applies the production spacing/prominence detector. `Retained chunks` also applies "
        "the production motion, magnetic-support, bad-sample, and slope filters.",
        "- Metrics are calculated within each recording. Each setup cell is the median recording metric; "
        "overall sensitivity summaries give each setup equal weight.",
        "- Anchor error is the maximum displacement error over the actual chunk caused solely by setting "
        "the measured residual center velocity to zero: `|v_ref(t_i)| max(|t-t_i|)`.",
        "",
        "## Selection",
        "",
        "| Setup | Recordings | All extrema | Filtered ZV | Retained | Median filtered/all | Median retained/filtered |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in selection_setup:
        lines.append(
            f"| {row['setup']} | {row['recording_count']} | {row['all_extrema_count_total']} | "
            f"{row['filtered_zv_count_total']} | {row['retained_chunk_count_total']} | "
            f"{fmt(100 * row['recording_median_filtered_fraction_of_extrema'])}% | "
            f"{fmt(100 * row['recording_median_retained_fraction_of_filtered'])}% |"
        )
    lines.extend(
        [
            "",
            f"## Primary results ({args.primary_cutoff_hz:g} Hz reference velocity)",
            "",
            "Each velocity and error entry is the median across recordings of that recording's indicated statistic.",
            "",
            "| Setup | Stage | Valid points | Median |v| (mm/s) | p95 |v| (mm/s) | Median anchor error (mm) | p95 anchor error (mm) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in primary:
        lines.append(
            f"| {row['setup']} | {row['stage_label']} | {row['valid_point_count_total']} | "
            f"{fmt(row['recording_median_abs_velocity_median_mm_s'])} | "
            f"{fmt(row['recording_median_abs_velocity_p95_mm_s'])} | "
            f"{fmt(row['recording_median_anchor_error_median_mm'], 2)} | "
            f"{fmt(row['recording_median_anchor_error_p95_mm'], 2)} |"
        )
    lines.extend(
        [
            "",
            "## Reference-filter sensitivity",
            "",
            "The entries below are setup-balanced medians of the recording-level p95 statistics.",
            "",
            "| Cutoff (Hz) | Stage | p95 |v| (mm/s) | p95 anchor error (mm) |",
            "|---:|---|---:|---:|",
        ]
    )
    for row in overall_rows:
        lines.append(
            f"| {row['reference_cutoff_hz']:g} | {row['stage_label']} | "
            f"{fmt(row['setup_balanced_recording_median_abs_velocity_p95_mm_s'])} | "
            f"{fmt(row['setup_balanced_recording_median_anchor_error_p95_mm'], 2)} |"
        )
    lines.extend(
        [
            "",
            "## Findings",
            "",
            f"At the primary cutoff, retained calibration centers have a setup-balanced recording-median "
            f"absolute reference velocity of {retained_primary['setup_balanced_recording_median_abs_velocity_median_mm_s']:.1f} mm/s; "
            f"the corresponding p95 statistic is {retained_primary['setup_balanced_recording_median_abs_velocity_p95_mm_s']:.1f} mm/s. "
            f"These imply median and p95 anchor-only chunk errors of "
            f"{retained_primary['setup_balanced_recording_median_anchor_error_median_mm']:.1f} mm and "
            f"{retained_primary['setup_balanced_recording_median_anchor_error_p95_mm']:.1f} mm, respectively.",
            "",
            f"The production chunk filters reduce the setup-balanced p95 anchor error by {p95_reduction_pct:.1f}% relative "
            f"to all filtered ZV candidates and improve this statistic in {improved_recordings}/{len(logs)} recordings. "
            f"The retained-stage p95 is still {min(retained_setup_p95):.1f}–{max(retained_setup_p95):.1f} mm "
            f"across setups at the primary cutoff and {min(retained_sensitivity_p95):.1f}–{max(retained_sensitivity_p95):.1f} mm "
            f"across the tested reference bandwidths. On this evidence, the retained centers should not be described as "
            f"accurate enough to make ZV anchoring error negligible.",
            "",
            "The unfiltered-extrema row is not a performance baseline: it contains many small noise extrema during nearly "
            "stationary periods. The prominence/spacing filter intentionally selects larger motion events, so an increase "
            "from `All extrema` to `Filtered ZV` does not by itself show that the detector worsens timing.",
            "",
            "## Contribution to observed chunk error",
            "",
            "This comparison measures absolute displacement error over every noncenter sample in each retained chunk. "
            "`Add reference center velocity` adds `v_ref(t_i)(t-t_i)` to the existing inertial displacement. "
            "`Oracle linear correction` instead fits the best velocity-like linear term using the complete reference chunk.",
            "",
            "| Method | Absolute-error p50 (mm) | Absolute-error p95 (mm) | RMSE (mm) |",
            "|---|---:|---:|---:|",
        ]
    )
    for method in CORRECTION_LABELS:
        row = primary_correction[method]
        lines.append(
            f"| {row['method_label']} | "
            f"{fmt(row['setup_balanced_recording_median_abs_error_p50_mm'], 2)} | "
            f"{fmt(row['setup_balanced_recording_median_abs_error_p95_mm'], 2)} | "
            f"{fmt(row['setup_balanced_recording_median_error_rmse_mm'], 2)} |"
        )
    lines.extend(
        [
            "",
            "The reference-velocity correction is sensitive to the differentiation bandwidth:",
            "",
            "| Reference cutoff (Hz) | Current p50 (mm) | Corrected p50 (mm) | Current p95 (mm) | Corrected p95 (mm) |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    correction_by_cutoff = {
        (row["reference_cutoff_hz"], row["method"]): row
        for row in correction_overall
    }
    for cutoff in args.reference_cutoffs_hz:
        current = correction_by_cutoff[(cutoff, "current")]
        corrected = correction_by_cutoff[(cutoff, "reference_velocity")]
        lines.append(
            f"| {cutoff:g} | "
            f"{fmt(current['setup_balanced_recording_median_abs_error_p50_mm'], 2)} | "
            f"{fmt(corrected['setup_balanced_recording_median_abs_error_p50_mm'], 2)} | "
            f"{fmt(current['setup_balanced_recording_median_abs_error_p95_mm'], 2)} | "
            f"{fmt(corrected['setup_balanced_recording_median_abs_error_p95_mm'], 2)} |"
        )
    lines.extend(
        [
            "",
            "At the primary 10 Hz cutoff, adding the measured reference center velocity increases all three error metrics. "
            "At 20 Hz it improves them, while 5 Hz again worsens them. The anchor-only error above is therefore a controlled counterfactual under "
            "otherwise exact acceleration, not an additive decomposition of the observed chunk error. Acceleration projection, "
            "high-pass filtering, integration error, and reference-velocity bandwidth interact with the zero-velocity assumption. "
            "This audit does not yield a bandwidth-independent estimate of its contribution to observed chunk error.",
            "",
            "The oracle linear term shows that a fitted drift/velocity degree of freedom could reduce error substantially, but it "
            "uses the entire reference chunk and absorbs acceleration error as well as initial-velocity error. It is an upper-bound "
            "diagnostic rather than a deployable ZV correction.",
            "",
            "## Interpretation boundary",
            "",
            "These results test the zero-velocity assumption at the centers selected by the production magnetic and chunk filters. "
            "The anchor-error metric isolates the consequence of residual center velocity. It does not include accelerometer error, "
            "double-integration drift, magnetic-model mismatch, or total end-to-end travel error. This cohort was used during method "
            "development, so the audit is retrospective rather than prospective held-out validation.",
            "",
            "## Outputs",
            "",
            "- `recording_summary.csv`: recording-level metrics used for aggregation.",
            "- `setup_summary.csv`: setup-level medians.",
            "- `overall_summary.csv`: setup-balanced sensitivity summary.",
            "- `selection_recordings.csv` and `selection_setups.csv`: selection counts and retention.",
            "- `sampled_points.csv`: deterministic point sample for inspection at the primary cutoff.",
            "- `chunk_error_*_summary.csv`: current, reference-velocity-corrected, and oracle-linear chunk errors.",
            "- `manifest.json`: parameters, input fingerprints, hashes, and aggregation rules.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", dest="set_name", default="front-default", help="Registry set (default: front-default)")
    parser.add_argument("--logs", nargs="*", default=[], help="Explicit log IDs instead of a registry set")
    parser.add_argument("--registry", type=Path, default=REPO_ROOT / "logs" / "registry.toml")
    parser.add_argument("--cache-root", type=Path, default=REPO_ROOT / "backend" / "run_artifacts")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "reports" / "front_zv" / "accuracy")
    parser.add_argument("--reference-cutoffs-hz", nargs="+", type=float, default=[5.0, 10.0, 20.0])
    parser.add_argument("--primary-cutoff-hz", type=float, default=10.0)
    parser.add_argument("--reference-filter-order", type=int, default=4)
    parser.add_argument("--bad-reference-halo-s", type=float, default=0.08)
    parser.add_argument("--reference-edge-s", type=float, default=0.5)
    parser.add_argument("--max-logs-per-setup", type=int)
    parser.add_argument("--point-export-limit", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow-stale-cache", action="store_true")
    args = parser.parse_args()
    args.reference_cutoffs_hz = sorted(set(args.reference_cutoffs_hz))
    if args.primary_cutoff_hz not in args.reference_cutoffs_hz:
        parser.error("--primary-cutoff-hz must be present in --reference-cutoffs-hz")
    if args.reference_filter_order < 1 or args.bad_reference_halo_s < 0 or args.reference_edge_s < 0:
        parser.error("Filter order must be positive and exclusion margins non-negative")
    if args.point_export_limit < 0:
        parser.error("--point-export-limit must be non-negative")
    return args


def main() -> int:
    args = parse_args()
    logs = select_logs(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    recording_rows: list[dict[str, Any]] = []
    correction_recording_rows: list[dict[str, Any]] = []
    selection_rows: list[dict[str, Any]] = []
    sampled_rows: list[dict[str, Any]] = []
    provenance: list[dict[str, Any]] = []
    for index, log in enumerate(logs, start=1):
        print(f"[{index}/{len(logs)}] {log.log_id}")
        rows, correction_rows, selection, samples, source = analyze_log(log, args, rng)
        recording_rows.extend(rows)
        correction_recording_rows.extend(correction_rows)
        selection_rows.append(selection)
        sampled_rows.extend(samples)
        provenance.append(source)

    setup_rows = aggregate_setup(recording_rows)
    overall_rows = aggregate_overall(setup_rows)
    selection_setup = aggregate_selection(selection_rows)
    correction_setup_rows = aggregate_correction_setup(correction_recording_rows)
    correction_overall_rows = aggregate_correction_overall(correction_setup_rows)

    write_csv(args.output_dir / "recording_summary.csv", recording_rows)
    write_csv(args.output_dir / "setup_summary.csv", setup_rows)
    write_csv(args.output_dir / "overall_summary.csv", overall_rows)
    write_csv(args.output_dir / "selection_recordings.csv", selection_rows)
    write_csv(args.output_dir / "selection_setups.csv", selection_setup)
    write_csv(args.output_dir / "chunk_error_recording_summary.csv", correction_recording_rows)
    write_csv(args.output_dir / "chunk_error_setup_summary.csv", correction_setup_rows)
    write_csv(args.output_dir / "chunk_error_overall_summary.csv", correction_overall_rows)
    if sampled_rows:
        write_csv(args.output_dir / "sampled_points.csv", sampled_rows)

    report = render_report(
        args,
        logs,
        recording_rows,
        setup_rows,
        overall_rows,
        selection_setup,
        correction_overall_rows,
    )
    report_path = args.output_dir / "report.md"
    report_path.write_text(report, encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "command_parameters": {
            "set": args.set_name,
            "logs": args.logs,
            "reference_cutoffs_hz": args.reference_cutoffs_hz,
            "primary_cutoff_hz": args.primary_cutoff_hz,
            "reference_filter_order": args.reference_filter_order,
            "bad_reference_halo_s": args.bad_reference_halo_s,
            "reference_edge_s": args.reference_edge_s,
            "max_logs_per_setup": args.max_logs_per_setup,
            "point_export_limit": args.point_export_limit,
            "seed": args.seed,
            "allow_stale_cache": args.allow_stale_cache,
        },
        "definitions": {
            "analysis_unit": "recording; setup cells are medians across recordings",
            "overall_aggregation": "median of setup-level recording medians",
            "reference_velocity": f"order-{args.reference_filter_order} zero-phase Butterworth low-pass travel, then numpy.gradient",
            "anchor_error_mm": "abs(reference_velocity_mm_s) * maximum elapsed time from center to either chunk edge",
            "chunk_error": "absolute error between inertially reconstructed and reference-relative displacement at each noncenter retained-chunk sample",
            "reference_velocity_correction": "add reference_velocity_at_center * elapsed_time_from_center",
            "oracle_linear_correction": "least-squares linear-in-time correction fitted to the complete reference chunk",
            "all_extrema": "local extrema with a complete production-sized chunk",
            "filtered_zv": "cached production ZV points with a complete production-sized chunk",
            "retained_chunk": "filtered ZV centers passing all production calibration-chunk selection filters",
        },
        "outputs": {
            name: sha256_file(args.output_dir / name)
            for name in (
                "recording_summary.csv",
                "setup_summary.csv",
                "overall_summary.csv",
                "selection_recordings.csv",
                "selection_setups.csv",
                "chunk_error_recording_summary.csv",
                "chunk_error_setup_summary.csv",
                "chunk_error_overall_summary.csv",
                "report.md",
            )
        },
        "inputs": provenance,
    }
    if sampled_rows:
        manifest["outputs"]["sampled_points.csv"] = sha256_file(args.output_dir / "sampled_points.csv")
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
