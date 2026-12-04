"""Summarize evaluated duration and supported travel bins across recordings."""
import csv
from pathlib import Path

import numpy as np

from stats_aggregator import TRAVEL_BIN_MIN_POINTS, build_mask, make_travel_bins

ROOT = Path(__file__).resolve().parents[1]


def main():
    results = ROOT / "results"
    with (results / "table-validation-setups-recordings.csv").open() as stream:
        recordings = list(csv.DictReader(stream))
    counts = []
    for row in recordings:
        with np.load(ROOT / "backend/run_artifacts" / row["log"] / "cache/all.npz") as cache:
            mask = build_mask(cache, "travel/solved", "travel")
            travel = cache["travel__x"].ravel()[mask]
            counts.append(sum(np.count_nonzero(b.mask(travel)) >= TRAVEL_BIN_MIN_POINTS
                              for b in make_travel_bins()))
    durations = [float(row["duration_s"]) for row in recordings]
    (results / "recording-coverage.txt").write_text(
        f"Recordings: {len(recordings)}\nMedian evaluated duration (s): {np.median(durations):g}\n"
        f"Eligible bins per recording: median {np.median(counts):g}, range {min(counts)}–{max(counts)}\n"
    )


if __name__ == "__main__":
    main()
