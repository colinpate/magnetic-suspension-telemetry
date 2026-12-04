"""Score the production Tyee recordings and replay the 1.5 G training-floor test."""
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib

import numpy as np
import pandas as pd

from stats_aggregator import build_mask, error_vector, make_travel_bins, summarize_binned_rmse, TRAVEL_BIN_MIN_POINTS

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work/tyee-1500mg"


def score(cache, log):
    with np.load(cache / log / "cache/all.npz") as z:
        mask = build_mask(z, "travel/solved", "travel")
        travel = z["travel__x"].ravel()[mask]
        low = (travel >= 0) & (travel < 20)
        field = z["mag/norm/corr/lpf__x"].ravel()[mask]
        row = {"log": log, "low_bin_baseline_gap_G":
               (float(z["mag_baseline"].flat[0]) - np.median(field[low])) / 1000}
        for key in ("travel/mag_model", "travel/solved"):
            err = error_vector(z[key + "__x"].ravel()[mask], travel, center=True)
            bins = summarize_binned_rmse(err, travel)
            if key == "travel/solved":
                row["final_bin_rmse_mm"] = bins["bin_rmse"]
            else:
                for b in make_travel_bins():
                    if bins[b.key + "_n"] >= TRAVEL_BIN_MIN_POINTS:
                        row[b.label] = bins[b.key + "_rmse"]
        return row


def main():
    logs = tomllib.loads((ROOT / "cohort.toml").read_text())["setup_logs"]["tyee_6_pod_v2"]
    # The alternative pipeline gets its own source tree and cache fingerprints.
    # The historical override also changes the initial field guess in fit_model.
    backend = WORK / "backend"
    shutil.copytree(ROOT / "backend", backend, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("run_artifacts", "__pycache__"))
    core = backend / "mag_to_travel_model_core.py"
    original = "self.min_mag = baseline_min_mag"
    source = core.read_text()
    if source.count(original) != 1:
        raise ValueError("Could not locate the production chunk minimum-field gate")
    core.write_text(source.replace(original, "self.min_mag = 1500 # baseline_min_mag"))
    # The registry resolves input paths relative to its own location.
    # Link the input folder so this study shares the same 42 CSVs.
    if not (WORK / "logs").exists():
        (WORK / "logs").symlink_to(ROOT / "logs", target_is_directory=True)
    rows = []
    for log in logs:
        rows.append(dict(condition="production", **score(ROOT / "backend/run_artifacts", log)))
        subprocess.run([sys.executable, backend / "pipeline.py", log], cwd=WORK, check=True)
        rows.append(dict(condition="1500mg", **score(backend / "run_artifacts", log)))
    frame = pd.DataFrame(rows)
    frame.to_csv(ROOT / "results/tyee-by-recording.csv", index=False)
    base = frame[frame.condition == "production"]
    other = [b.label for b in make_travel_bins() if b.start_mm > 0 and b.label in base]
    print("Production mean 0–20 mm bin RMSE:", base["0-20"].mean())
    print("Production mean remaining eligible recording-bin RMSE:", base[other].stack().mean())
    print("Median baseline minus low-bin field (G):", base.low_bin_baseline_gap_G.median())
    print(frame.groupby("condition").final_bin_rmse_mm.mean())


if __name__ == "__main__":
    main()
