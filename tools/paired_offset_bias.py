from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

root = Path.cwd()
sys.path[:0] = [str(root / "backend"), str(root / "tools")]
from classes.log_config import attach_log_config
from classes.time_series import TimeSeries
from evaluation_baselines import project_bad_mask
from fusion import ApplyMagTravelRefPoint, GetMagTravelRefPoint
from log_registry import load_registry
from run_provenance import sha256_json, source_tree_manifest
from stats_aggregator import build_mask, load_active_mask

mag = "mag/nuisance/corrected/norm"
accel = "accel/lpfhp/proj"
baseline = "mag/nuisance/corrected/baseline"
raw = "travel/mag_nuisance/corrected"
adjusted = raw + "/adj"
anchor = "mag_travel_ref_point"
coeffs = "mag_model_coeffs"
bad_mag = "mag/norm/bad_mask"
finder = GetMagTravelRefPoint(name="get_mag_travel_ref_point",
                             inputs=(mag, accel, baseline, "travel"), outputs=(anchor,),
                             ref_mag_range=1875, min_ref_points=3)
apply = ApplyMagTravelRefPoint(name="apply_mag_travel_ref_point",
                              inputs=(raw, mag, accel, bad_mag, anchor, coeffs), outputs=("replayed",))
source_hash = sha256_json(source_tree_manifest(root))
labels = {"Specialized Stumpjumper": "Stumpjumper", "Transition TR11": "TR11",
          "Transition TR11 2025": "TR11 2025", "Rocky Mountain Slayer 30 2023": "Slayer",
          "Propain Tyee 6": "Tyee 6"}

def score(log):
    path = root / "backend/run_artifacts" / log.log_id
    manifest = json.loads((path / "run.json").read_text())
    assert manifest["status"] == "success" and manifest["pipeline_code_sha256"] == source_hash, log.log_id
    assert manifest["resolved_config_sha256"] == sha256_json(log.processing_config), log.log_id
    with np.load(path / "cache/all.npz") as data:
        def series(key, units="", meta=None):
            return TimeSeries(data[key + "__t"], data[key + "__x"], units=units, meta=meta or {})

        mag_t = data[mag + "__t"]
        fs = 1 / np.median(np.diff(mag_t))
        truth = series("travel")
        ws = {mag: series(mag, "milli-Gauss", {"fs_hz": fs}), accel: series(accel, "m/s^2"),
              raw: series(raw), bad_mag: series(bad_mag), "travel": truth,
              baseline: data[baseline], coeffs: data[coeffs]}
        attach_log_config(ws, log.processing_config)
        assert finder.param(ws, "fixed_reference", None) is None
        messages = StringIO()
        with redirect_stdout(messages):
            finder.run(ws)
            apply.run(ws)
        np.testing.assert_allclose(ws[anchor], data[anchor], rtol=1e-10, atol=1e-8, err_msg=log.log_id)
        production = ws["replayed"].x.ravel()
        np.testing.assert_allclose(production, data[adjusted + "__x"].ravel(), rtol=1e-10,
                                   atol=1e-8, err_msg=log.log_id)
        assert np.array_equal(truth.t, data[adjusted + "__t"]), log.log_id
        diagnostics = messages.getvalue()
        bump_used = not ("zero-travel magnetic reference" in diagnostics or "Ref-point fallback:" in diagnostics)
        setup = labels[log.metadata["bike_model"]]
        row = dict(log=log.log_id, setup=setup, production_used_bump=bump_used,
                   cache_run_at=manifest["generated_at"],
                   pipeline_code_sha256=manifest["pipeline_code_sha256"],
                   resolved_config_sha256=manifest["resolved_config_sha256"])
        if not bump_used:
            return row
        # A nonfinite anchor explicitly invokes the production percentile fallback.
        ws[anchor] = np.array([np.nan, np.nan])
        with redirect_stdout(StringIO()) as output:
            apply.run(ws)
        assert "Ref-point fallback: absolute reference contains non-finite values" in output.getvalue()
        fallback = ws["replayed"].x.ravel()
        residual_bump = production - truth.x.ravel()
        residual_fallback = fallback - truth.x.ravel()
        finite = np.isfinite(residual_bump) & np.isfinite(residual_fallback)
        masks = {
            "paper": build_mask(data, adjusted, "travel") & finite,
            "scatter": load_active_mask(data) & finite
                       & ~project_bad_mask(data["angle/bad_mask__t"], data["angle/bad_mask__x"], truth.t),
        }
        for name, mask in masks.items():
            assert mask.any(), log.log_id
            bump_bias = residual_bump[mask].mean()
            fallback_bias = residual_fallback[mask].mean()
            row.update({f"{name}_samples": int(mask.sum()), f"{name}_bump_bias_mm": bump_bias,
                        f"{name}_fallback_bias_mm": fallback_bias,
                        f"{name}_improvement_mm": abs(fallback_bias) - abs(bump_bias)})
        return row

logs = load_registry().select(set_name="front-default")
frame = pd.DataFrame(score(log) for log in logs)
used = frame.production_used_bump
frame.to_csv(root / "results/paired-offset-bias-by-log.csv", index=False)
print(f"Bump anchor used on {used.sum()} of {len(frame)} recordings.")
print("Median reduction in absolute bias (mm):", frame.loc[used, "paper_improvement_mm"].median())
