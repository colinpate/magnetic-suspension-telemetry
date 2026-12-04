#!/usr/bin/env python3
"""Create the two-panel magnetic-model example figure for the paper."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "sus-matplotlib-cache")
)
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import AutoMinorLocator, MaxNLocator  # noqa: E402

from tools.stats_aggregator import (  # noqa: E402
    build_angle_bad_mask,
    build_imu_bad_mask,
    flatten_1d,
)


MAG_KEY = "mag/norm/corr/lpf"
TRAVEL_KEY = "travel"
PREDICTION_KEY = "travel/mag_model"
MAX_SCATTER_POINTS = 60000
FIGURE_WIDTH_IN = 3.5
FIGURE_HEIGHT_IN = 1.8
LABEL_SIZE_PT = 8.5


@dataclass(frozen=True)
class PlotData:
    time_s: np.ndarray
    mag_mg: np.ndarray
    reference_mm: np.ndarray
    prediction_mm: np.ndarray
    valid: np.ndarray


@dataclass(frozen=True)
class WindowSelection:
    method: str
    start_offset_s: float
    start_time_s: float
    stop_time_s: float
    duration_s: float
    reference_range_mm: float
    candidate_count: int
    seed: int | None


def cache_series(
    cache: np.lib.npyio.NpzFile, key: str
) -> tuple[np.ndarray, np.ndarray]:
    try:
        return flatten_1d(cache[f"{key}__t"]), flatten_1d(cache[f"{key}__x"])
    except KeyError as error:
        raise KeyError(f"Cache is missing series {key!r}") from error


def load_plot_data(cache_path: Path) -> PlotData:
    if not cache_path.exists():
        raise FileNotFoundError(f"Missing pipeline cache: {cache_path}")

    with np.load(cache_path, allow_pickle=False) as cache:
        if f"{MAG_KEY}__x" not in cache:
            raise ValueError(
                f"Cache does not contain {MAG_KEY!r}; this figure targets the "
                "front magnitude-based pipeline"
            )
        time_s, reference_mm = cache_series(cache, TRAVEL_KEY)
        mag_time_s, mag_mg = cache_series(cache, MAG_KEY)
        prediction_time_s, prediction_mm = cache_series(cache, PREDICTION_KEY)

        for label, other_time_s in (
            (MAG_KEY, mag_time_s),
            (PREDICTION_KEY, prediction_time_s),
        ):
            if other_time_s.shape != time_s.shape or not np.allclose(
                other_time_s, time_s, rtol=0, atol=1e-7
            ):
                raise ValueError(f"{label!r} is not aligned with reference travel")

        valid = (
            np.isfinite(time_s)
            & np.isfinite(reference_mm)
            & np.isfinite(mag_mg)
            & np.isfinite(prediction_mm)
            & ~build_angle_bad_mask(cache, time_s)
            & ~build_imu_bad_mask(cache, time_s)
        )

    if np.any(np.diff(time_s) <= 0):
        raise ValueError("Reference timestamps must be strictly increasing")
    if int(np.sum(valid)) < 2:
        raise ValueError("Fewer than two valid samples are available")
    return PlotData(time_s, mag_mg, reference_mm, prediction_mm, valid)


def window_mask(time_s: np.ndarray, start_time_s: float, duration_s: float) -> np.ndarray:
    dt_s = float(np.median(np.diff(time_s)))
    tolerance_s = max(1e-9, dt_s * 1e-6)
    return (time_s >= start_time_s - tolerance_s) & (
        time_s <= start_time_s + duration_s + tolerance_s
    )


def reference_range(data: PlotData, mask: np.ndarray) -> float:
    values = data.reference_mm[mask & data.valid]
    if len(values) < 2:
        return float("nan")
    return float(np.ptp(values))


def candidate_offsets(max_offset_s: float, step_s: float) -> np.ndarray:
    if not np.isfinite(step_s) or step_s <= 0:
        raise ValueError("--window-step-s must be positive")
    offsets = np.arange(0.0, max_offset_s + 0.5 * step_s, step_s)
    offsets = offsets[offsets <= max_offset_s + 1e-9]
    if len(offsets) == 0 or max_offset_s - offsets[-1] > 1e-9:
        offsets = np.append(offsets, max_offset_s)
    return offsets


def validate_duration(data: PlotData, duration_s: float) -> float:
    if not np.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("--duration-s must be positive")
    dt_s = float(np.median(np.diff(data.time_s)))
    available_s = float(data.time_s[-1] - data.time_s[0])
    if duration_s > available_s + dt_s:
        raise ValueError(
            f"Requested duration {duration_s:g} s exceeds the available "
            f"{available_s:.3f} s"
        )
    return dt_s


def select_explicit_window(
    data: PlotData, *, start_offset_s: float, duration_s: float
) -> tuple[WindowSelection, np.ndarray]:
    dt_s = validate_duration(data, duration_s)
    if not np.isfinite(start_offset_s) or start_offset_s < 0:
        raise ValueError("--start-offset-s must be nonnegative")
    start_time_s = float(data.time_s[0] + start_offset_s)
    if start_time_s + duration_s > data.time_s[-1] + dt_s:
        maximum = max(0.0, data.time_s[-1] - data.time_s[0] - duration_s)
        raise ValueError(f"Window exceeds the log; maximum offset is {maximum:.3f} s")

    mask = window_mask(data.time_s, start_time_s, duration_s)
    travel_range_mm = reference_range(data, mask)
    if not np.isfinite(travel_range_mm):
        raise ValueError("Requested window has fewer than two valid samples")
    return (
        WindowSelection(
            "explicit_start_offset",
            float(start_offset_s),
            start_time_s,
            start_time_s + duration_s,
            float(duration_s),
            travel_range_mm,
            1,
            None,
        ),
        mask,
    )


def select_range_window(
    data: PlotData,
    *,
    duration_s: float,
    min_travel_range_mm: float,
    step_s: float,
    seed: int,
) -> tuple[WindowSelection, np.ndarray]:
    validate_duration(data, duration_s)
    if not np.isfinite(min_travel_range_mm) or min_travel_range_mm < 0:
        raise ValueError("--min-travel-range-mm must be nonnegative")

    max_offset_s = max(0.0, data.time_s[-1] - data.time_s[0] - duration_s)
    qualifying: list[tuple[float, float]] = []
    best_offset_s, best_range_mm = 0.0, float("-inf")
    for offset_s in candidate_offsets(max_offset_s, step_s):
        start_time_s = float(data.time_s[0] + offset_s)
        travel_range_mm = reference_range(
            data, window_mask(data.time_s, start_time_s, duration_s)
        )
        if not np.isfinite(travel_range_mm):
            continue
        if travel_range_mm > best_range_mm:
            best_offset_s, best_range_mm = float(offset_s), travel_range_mm
        if travel_range_mm >= min_travel_range_mm:
            qualifying.append((float(offset_s), travel_range_mm))

    if not qualifying:
        detail = (
            f"; best is {best_range_mm:.2f} mm at {best_offset_s:.2f} s"
            if np.isfinite(best_range_mm)
            else ""
        )
        raise ValueError(
            f"No {duration_s:g} s window reaches {min_travel_range_mm:g} mm{detail}"
        )

    rng = np.random.default_rng(seed)
    start_offset_s, travel_range_mm = qualifying[int(rng.integers(len(qualifying)))]
    start_time_s = float(data.time_s[0] + start_offset_s)
    mask = window_mask(data.time_s, start_time_s, duration_s)
    return (
        WindowSelection(
            "random_qualifying_range",
            start_offset_s,
            start_time_s,
            start_time_s + duration_s,
            float(duration_s),
            travel_range_mm,
            len(qualifying),
            int(seed),
        ),
        mask,
    )


def configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": LABEL_SIZE_PT,
            "axes.labelsize": LABEL_SIZE_PT,
            "axes.titlesize": LABEL_SIZE_PT,
            "xtick.labelsize": LABEL_SIZE_PT,
            "ytick.labelsize": LABEL_SIZE_PT,
            "legend.fontsize": LABEL_SIZE_PT,
            "axes.linewidth": 0.65,
            "pdf.fonttype": 42,
        }
    )


def plot_figure(
    data: PlotData,
    window: np.ndarray,
    *,
    output_base: Path,
    seed: int,
) -> tuple[Path, Path]:
    configure_plot_style()
    rng = np.random.default_rng(seed)
    scatter_index = np.flatnonzero(data.valid)
    if len(scatter_index) > MAX_SCATTER_POINTS:
        scatter_index = np.sort(
            rng.choice(scatter_index, size=MAX_SCATTER_POINTS, replace=False)
        )

    curve_index = np.flatnonzero(data.valid)
    curve_index = curve_index[np.argsort(data.mag_mg[curve_index])]
    if len(curve_index) > 2000:
        curve_index = curve_index[
            np.linspace(0, len(curve_index) - 1, 2000, dtype=int)
        ]

    fig, axes = plt.subplots(
        1, 2, figsize=(FIGURE_WIDTH_IN, FIGURE_HEIGHT_IN), sharey=True
    )
    reference_color, model_color = "#303030", "#0072B2"
    axes[0].scatter(
        data.mag_mg[scatter_index],
        data.reference_mm[scatter_index],
        s=2.2,
        color=reference_color,
        alpha=0.18,
        linewidths=0,
        rasterized=True,
    )
    axes[0].plot(
        data.mag_mg[curve_index],
        data.prediction_mm[curve_index],
        color=model_color,
        linewidth=1.35,
    )
    axes[0].set_xlabel("Magnetic magnitude (mG)")
    axes[0].set_title("(a) Magnetic calibration", pad=1.5)
    axes[0].set_ylabel("Travel (mm)", labelpad=1.5)

    window_index = np.flatnonzero(window)
    window_time_s = data.time_s[window_index]
    relative_time_s = window_time_s - window_time_s[0]
    reference_mm = data.reference_mm[window_index].copy()
    prediction_mm = data.prediction_mm[window_index].copy()
    reference_mm[~data.valid[window_index]] = np.nan
    prediction_mm[~data.valid[window_index]] = np.nan
    axes[1].plot(
        relative_time_s,
        reference_mm,
        color=reference_color,
        linewidth=1.05,
        label="Reference",
    )
    axes[1].plot(
        relative_time_s,
        prediction_mm,
        color=model_color,
        linewidth=1.15,
        label="Magnetic model",
    )
    axes[1].set_xlabel("Time in window (s)")
    axes[1].set_title("(b) Example trajectory", pad=1.5)

    for axis in axes:
        axis.grid(color="#D9D9D9", linewidth=0.45, alpha=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        axis.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
        axis.xaxis.set_minor_locator(AutoMinorLocator(2))
        axis.yaxis.set_minor_locator(AutoMinorLocator(2))
        axis.tick_params(which="major", length=2.7, pad=1.5, width=0.65)
        axis.tick_params(which="minor", length=1.5, width=0.5)
        axis.set_ylim((0, 200))

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=2,
        frameon=False,
        handlelength=1.5,
        columnspacing=1.0,
        handletextpad=0.5,
        borderaxespad=0,
    )
    fig.subplots_adjust(left=0.135, right=0.985, bottom=0.235, top=0.80, wspace=0.10)

    output_base.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = output_base.with_suffix(".pdf")
    png_path = output_base.with_suffix(".png")
    # Preserve the physical width: tight cropping would change the text scale
    # when LaTeX fits the exported page to one IEEE column.
    fig.savefig(pdf_path, bbox_inches=None)
    fig.savefig(png_path, dpi=400, bbox_inches=None)
    plt.close(fig)
    return pdf_path, png_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate the two-panel magnetic-model example figure.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("log", help="Processed front-pipeline log ID.")
    parser.add_argument("--duration-s", type=float, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--start-offset-s",
        "--start-s",
        dest="start_offset_s",
        type=float,
        help="Window start relative to the first cached sample.",
    )
    group.add_argument(
        "--min-travel-range-mm",
        type=float,
        help="Minimum reference peak-to-peak range for a randomly chosen window.",
    )
    parser.add_argument("--window-step-s", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=REPO_ROOT / "backend" / "run_artifacts",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output base or .pdf/.png path; PDF, PNG, and JSON are written.",
    )
    return parser.parse_args()


def output_base(log_name: str, requested: Path | None) -> Path:
    path = requested or (
        REPO_ROOT
        / "reports"
        / "paper-magnetic-calibration-example"
        / "fig-magnetic-calibration-example"
    )
    if path.suffix.lower() in {".pdf", ".png", ".json"}:
        return path.with_suffix("")
    return path


def main() -> None:
    args = parse_args()
    cache_path = args.cache_root / args.log / "cache" / "all.npz"
    data = load_plot_data(cache_path)
    if args.start_offset_s is not None:
        selected, window = select_explicit_window(
            data, start_offset_s=args.start_offset_s, duration_s=args.duration_s
        )
    else:
        selected, window = select_range_window(
            data,
            duration_s=args.duration_s,
            min_travel_range_mm=args.min_travel_range_mm,
            step_s=args.window_step_s,
            seed=args.seed,
        )

    base = output_base(args.log, args.output)
    pdf_path, png_path = plot_figure(data, window, output_base=base, seed=args.seed)

    run_path = cache_path.parents[1] / "run.json"
    run = json.loads(run_path.read_text()) if run_path.exists() else {}
    metadata = {
        "artifact_id": "fig-magnetic-calibration-example",
        "log": args.log,
        "series": {
            "magnetic_magnitude": MAG_KEY,
            "reference_travel": TRAVEL_KEY,
            "predicted_travel": PREDICTION_KEY,
        },
        "window": asdict(selected),
        "window_selection": {
            "min_travel_range_mm": args.min_travel_range_mm,
            "window_step_s": args.window_step_s,
        },
        "run_fingerprint": run.get("run_fingerprint"),
        "layout": {
            "width_in": FIGURE_WIDTH_IN,
            "height_in": FIGURE_HEIGHT_IN,
            "label_size_pt": LABEL_SIZE_PT,
            "font_family": "Times New Roman",
        },
    }
    metadata_path = base.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")

    print(
        f"Selected offset {selected.start_offset_s:.3f} s for "
        f"{selected.duration_s:.3f} s; reference range "
        f"{selected.reference_range_mm:.2f} mm "
        f"({selected.candidate_count} candidate(s))."
    )
    for path in (pdf_path, png_path, metadata_path):
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
