#!/usr/bin/env python3
"""Compare unfiltered calibration-center candidates with reference motion.

Production magnetic ZV candidates retain the detector's spacing/prominence
selection and complete-window requirement, but no downstream calibration-chunk
quality filters are applied. Circular-shift and uniform-random controls are
candidate-count matched before the same reference-validity exclusions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.signal import butter, sosfiltfilt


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
    local_extrema,
    make_model_core,
    project_bad_mask,
    select_logs,
    setup_id,
    setup_label,
    write_csv,
)
from analyze_front_zv_random_center_control import (  # noqa: E402
    CONTROL_MODES,
    select_control_centers,
)


MODES = ("production", *CONTROL_MODES)
MODE_LABELS = {
    "production": "Production magnetic ZV",
    "circular_shift": "Circular shift",
    "uniform_random": "Uniform random",
}


def reference_travel(travel: np.ndarray, *, cutoff_hz: float, fs_hz: float) -> np.ndarray:
    """Return cached native-40-Hz travel or an additional lower cutoff."""
    if np.isclose(cutoff_hz, 40.0):
        return travel.copy()
    if not 0 < cutoff_hz < 40.0:
        raise ValueError("Reference cutoff must be in (0, 40] Hz")
    return sosfiltfilt(
        butter(4, cutoff_hz, btype="lowpass", fs=fs_hz, output="sos"),
        travel,
    )


def nearest_extremum_distance_s(
    point_times: np.ndarray,
    extremum_times: np.ndarray,
) -> np.ndarray:
    insertion = np.searchsorted(extremum_times, point_times)
    left = np.clip(insertion - 1, 0, len(extremum_times) - 1)
    right = np.clip(insertion, 0, len(extremum_times) - 1)
    return np.minimum(
        np.abs(point_times - extremum_times[left]),
        np.abs(point_times - extremum_times[right]),
    )


def aggregate(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    recording_rows: list[dict[str, Any]] = []
    recording_keys = sorted({(row["setup_id"], row["setup"], row["log"], row["reference_cutoff_hz"], row["mode"]) for row in rows})
    for setup, setup_label, log, cutoff, mode in recording_keys:
        selected = [row for row in rows if (row["setup_id"], row["log"], row["reference_cutoff_hz"], row["mode"]) == (setup, log, cutoff, mode)]
        recording_rows.append({
            "setup_id": setup,
            "setup": setup_label,
            "log": log,
            "reference_cutoff_hz": cutoff,
            "mode": mode,
            "mode_label": MODE_LABELS[mode],
            "trial_count": len(selected),
            "valid_point_count_median": float(np.median([row["valid_point_count"] for row in selected])),
            "mean_distance_ms": float(np.median([row["mean_distance_ms"] for row in selected])),
            "mean_abs_velocity_mm_s": float(np.median([row["mean_abs_velocity_mm_s"] for row in selected])),
        })

    setup_rows: list[dict[str, Any]] = []
    setup_keys = sorted({(row["setup_id"], row["setup"], row["reference_cutoff_hz"], row["mode"]) for row in recording_rows})
    for setup, setup_label, cutoff, mode in setup_keys:
        selected = [row for row in recording_rows if (row["setup_id"], row["reference_cutoff_hz"], row["mode"]) == (setup, cutoff, mode)]
        setup_rows.append({
            "setup_id": setup,
            "setup": setup_label,
            "reference_cutoff_hz": cutoff,
            "mode": mode,
            "mode_label": MODE_LABELS[mode],
            "recording_count": len(selected),
            "mean_distance_ms": float(np.median([row["mean_distance_ms"] for row in selected])),
            "mean_abs_velocity_mm_s": float(np.median([row["mean_abs_velocity_mm_s"] for row in selected])),
        })

    overall_rows: list[dict[str, Any]] = []
    for cutoff in sorted({row["reference_cutoff_hz"] for row in setup_rows}, reverse=True):
        for mode in MODES:
            selected = [row for row in setup_rows if row["reference_cutoff_hz"] == cutoff and row["mode"] == mode]
            overall_rows.append({
                "reference_cutoff_hz": cutoff,
                "mode": mode,
                "mode_label": MODE_LABELS[mode],
                "setup_count": len(selected),
                "mean_distance_ms": float(np.median([row["mean_distance_ms"] for row in selected])),
                "mean_abs_velocity_mm_s": float(np.median([row["mean_abs_velocity_mm_s"] for row in selected])),
            })
    return recording_rows, setup_rows, overall_rows


def report_markdown(overall_rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Unfiltered calibration-center reference-motion comparison",
        "",
        "Production candidates retain the magnetic ZV detector's spacing/prominence rules and complete-window requirement, but neither production nor control candidates pass through downstream chunk-quality filters.",
        "",
        "| Reference travel | Point selection | Mean distance to nearest reference extremum | Mean absolute reference velocity |",
        "| --- | --- | ---: | ---: |",
    ]
    for row in overall_rows:
        lines.append(
            f"| {row['reference_cutoff_hz']:g} Hz | {row['mode_label']} | "
            f"{row['mean_distance_ms']:.2f} ms | {row['mean_abs_velocity_mm_s']:.1f} mm/s |"
        )
    lines.extend([
        "",
        "Aggregation is the trial median within each recording, recording median within each setup, then the equal-weight median across setups.",
        "",
    ])
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", dest="set_name", default="front-default")
    parser.add_argument("--logs", nargs="*", default=[])
    parser.add_argument("--registry", type=Path, default=REPO_ROOT / "logs" / "registry.toml")
    parser.add_argument("--cache-root", type=Path, default=REPO_ROOT / "backend" / "run_artifacts")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "reports" / "front_zv" / "unfiltered_center_reference")
    parser.add_argument("--reference-cutoffs-hz", nargs="+", type=float, default=[20.0, 40.0])
    parser.add_argument("--bad-reference-halo-s", type=float, default=0.08)
    parser.add_argument("--reference-edge-s", type=float, default=0.5)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--max-logs-per-setup", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow-stale-cache", action="store_true")
    args = parser.parse_args()
    args.reference_cutoffs_hz = sorted(set(args.reference_cutoffs_hz), reverse=True)
    if args.trials < 1:
        parser.error("--trials must be positive")
    return args


def main() -> int:
    args = parse_args()
    logs = select_logs(args)
    trial_rows: list[dict[str, Any]] = []
    for log_index, log in enumerate(logs):
        data = load_log_arrays(log, args.cache_root, args.allow_stale_cache)
        model = make_model_core(log)
        time_s = data["time"]
        dt_s = float(np.median(np.diff(time_s)))
        fs_hz = 1.0 / dt_s
        production = complete_chunk_points(
            data["cached_zv"], sample_count=len(time_s), chunk_radius=model.chunk_rad
        )
        reference_bad = project_bad_mask(
            data["angle_bad_time"], data["angle_bad"], time_s,
            halo_s=args.bad_reference_halo_s,
        )
        edge_margin = max(model.chunk_rad, int(np.ceil(args.reference_edge_s / dt_s)))
        reference_valid = ~reference_bad & np.isfinite(data["travel"])
        reference_valid[:edge_margin] = False
        reference_valid[-edge_margin:] = False

        candidates: dict[str, list[np.ndarray]] = {"production": [production]}
        for mode_index, mode in enumerate(CONTROL_MODES):
            candidates[mode] = []
            for trial in range(args.trials):
                rng = np.random.default_rng(
                    np.random.SeedSequence([args.seed, log_index, mode_index, trial])
                )
                centers, _ = select_control_centers(
                    production,
                    sample_count=len(time_s),
                    chunk_radius=model.chunk_rad,
                    mode=mode,
                    rng=rng,
                )
                candidates[mode].append(centers)

        for cutoff_hz in args.reference_cutoffs_hz:
            travel = reference_travel(data["travel"], cutoff_hz=cutoff_hz, fs_hz=fs_hz)
            velocity = np.gradient(travel, time_s, edge_order=2)
            extrema = local_extrema(travel)
            extrema = extrema[reference_valid[extrema]]
            if not len(extrema):
                raise ValueError(f"{log.log_id}: no valid {cutoff_hz:g} Hz reference extrema")
            for mode, trial_candidates in candidates.items():
                for trial, centers in enumerate(trial_candidates):
                    valid_centers = centers[reference_valid[centers] & np.isfinite(velocity[centers])]
                    if not len(valid_centers):
                        raise ValueError(f"{log.log_id}: no reference-valid {mode} centers")
                    distances = nearest_extremum_distance_s(time_s[valid_centers], time_s[extrema])
                    trial_rows.append({
                        "setup_id": setup_id(log),
                        "setup": setup_label(log),
                        "log": log.log_id,
                        "reference_cutoff_hz": cutoff_hz,
                        "mode": mode,
                        "mode_label": MODE_LABELS[mode],
                        "trial": trial,
                        "candidate_count": len(centers),
                        "valid_point_count": len(valid_centers),
                        "mean_distance_ms": float(np.mean(distances) * 1000.0),
                        "mean_abs_velocity_mm_s": float(np.mean(np.abs(velocity[valid_centers]))),
                    })

    recording_rows, setup_rows, overall_rows = aggregate(trial_rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "trial_summary.csv", trial_rows)
    write_csv(args.output_dir / "recording_summary.csv", recording_rows)
    write_csv(args.output_dir / "setup_summary.csv", setup_rows)
    write_csv(args.output_dir / "overall_summary.csv", overall_rows)
    (args.output_dir / "report.md").write_text(report_markdown(overall_rows), encoding="utf-8")
    (args.output_dir / "manifest.json").write_text(json.dumps({
        "schema_version": 1,
        "parameters": {
            "set": args.set_name,
            "logs": args.logs,
            "reference_cutoffs_hz": args.reference_cutoffs_hz,
            "bad_reference_halo_s": args.bad_reference_halo_s,
            "reference_edge_s": args.reference_edge_s,
            "trials": args.trials,
            "max_logs_per_setup": args.max_logs_per_setup,
            "seed": args.seed,
            "allow_stale_cache": args.allow_stale_cache,
        },
        "definitions": {
            "production": "spacing/prominence-filtered magnetic ZV candidates with complete chunk windows; no downstream chunk filters",
            "controls": "candidate-count-matched circular shifts and uniform-random samples; no downstream chunk filters",
            "aggregation": "trial median within recording; recording median within setup; median across setup medians",
            "native_reference": "cached pipeline reference travel is used directly for 40 Hz; lower cutoffs add an order-4 zero-phase Butterworth low-pass",
        },
    }, indent=2) + "\n", encoding="utf-8")
    print(report_markdown(overall_rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
