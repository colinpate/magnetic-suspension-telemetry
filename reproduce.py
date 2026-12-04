"""Rebuild the paper results from the released recordings."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib

from tools.export_zv_table import export_zv_table

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
WORK = ROOT / "work"
SPEC = ROOT / "cohort.toml"


def run(script, *args):
    subprocess.run([sys.executable, ROOT / "tools" / script, *args], cwd=ROOT, check=True)


def main():
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(WORK / "matplotlib"))
    WORK.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "encoder-static-check.txt").open("w") as report:
        subprocess.run(
            [sys.executable, ROOT / "experiments/encoder_test/analyze.py"],
            cwd=ROOT, stdout=report, check=True,
        )
    logs = tomllib.loads(SPEC.read_text())["logs"]
    store = Path(tempfile.mkdtemp(prefix="stats-", dir=WORK))
    comparisons = ["travel/mag_model", "travel/solved", "travel/baseline/accel",
                   "travel/oracle/mag_power", "travel/fusion1"]
    flags = [arg for key in comparisons for arg in ("--require-comparison", key)]
    run("stats.py", "run", "paper-front", *logs, "--process", "--store", store, *flags)
    stats, = store.glob("*-paper-front")
    run("summarize_table0_dataset.py", "--stats", stats, "--output-dir", RESULTS)
    run("summarize_table1_performance.py", "--stats", stats,
        "--output", RESULTS / "table-end-to-end-performance.csv")
    run("summarize_table2_baselines.py", "--stats", stats, "--output-dir", RESULTS / "methods",
        "--no-copy-source")
    zv = WORK / "zv"
    run("front/zv_calibration/analyze_front_zv_unfiltered_center_reference.py",
        "--set", "front-default", "--trials", "10", "--seed", "0", "--output-dir", zv)
    export_zv_table(zv, RESULTS)
    run("plot_mag_model_example.py", "log-0058", "--duration-s", "3",
        "--min-travel-range-mm", "130", "--seed", "0",
        "--output", RESULTS / "fig-magnetic-calibration-example.pdf")
    run("recording_coverage.py")
    run("paired_offset_bias.py")
    run("tyee_diagnostics.py")
    trials = WORK / "transfer"
    run("mag_calibration_transfer_sweep.py", "run", SPEC, "--output-dir", trials)
    status = json.loads((trials / "status.json").read_text())
    if not status["complete"] or status["failed_trials"]:
        raise RuntimeError(f"Incomplete transfer experiment: {status}")
    run("analyze_mag_calibration_cross_setup.py", "--spec", SPEC, "--run-dir", trials,
        "--output-dir", RESULTS / "transfer")


if __name__ == "__main__":
    main()
