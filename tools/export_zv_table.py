import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ZV_TABLE = "table-zv-reference-motion"


def export_zv_table(source, destination):
    """Export the manuscript-selected 20 Hz rows without recomputing the study."""
    summary = source / "overall_summary.csv"
    with summary.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = [row for row in reader if float(row["reference_cutoff_hz"]) == 20.0]
    modes = ("production", "circular_shift", "uniform_random")
    if len(rows) != 3 or {row["mode"] for row in rows} != set(modes):
        raise ValueError(f"Expected exactly one selected 20 Hz row per mode in {summary}")
    rows.sort(key=lambda row: modes.index(row["mode"]))
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / f"{ZV_TABLE}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Magnetic ZV candidates and reference motion (20 Hz)", "",
        "| Point selection | Mean nearest-extremum distance (ms) | Mean absolute reference velocity (mm/s) |",
        "|---|---:|---:|",
        *[f"| {row['mode_label']} | {float(row['mean_distance_ms']):.2f} | "
          f"{float(row['mean_abs_velocity_mm_s']):.1f} |" for row in rows], "",
        "Before downstream chunk-quality filters. Mean across points; median across "
        "trials, recordings within setups, then equally weighted setup medians.",
    ]
    (destination / f"{ZV_TABLE}.md").write_text("\n".join(lines) + "\n")
    inputs = [summary, source / "manifest.json", source / "recording_summary.csv"]
    provenance = {
        "artifact_id": ZV_TABLE,
        "selection": {"reference_cutoff_hz": 20.0, "modes": list(modes)},
        "inputs": [{"path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT)
                    else str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                   for path in inputs],
    }
    (destination / f"{ZV_TABLE}-manifest.json").write_text(
        json.dumps(provenance, indent=2) + "\n")


