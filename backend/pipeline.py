from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Tuple
from argparse import ArgumentParser

from classes.sensor_loader import (
    Workspace,
    SensorLoader,
    AccelLoader,
    MagLoader,
    AngleLoader,
    LISMagLoader,
    GyroLoader,
)
from classes.step import Step, FilterStep, ChunkStep
from accel_rotation import (
    FilterChunkPairs, 
    FilterColinearPairs, 
    RotationFromPairs, 
    GetRelativeAccel, 
    GetAccelTravelVector, 
    ProjectAccel,
    GetAccelError,
    CorrectStaticOffset,
    GetIMUDropoutMask
)
from angle import AngleToTravel, FindBoringRegions
from mag import FindMagZVPoints, CorrectBadMag, MagMagnitude
from mag_nuisance import (
    MagNuisanceFullRateCorrection,
    MagNuisanceTravelCorrection,
)
from fusion import (
    ApplyMagTravelRefPoint,
    GetMagBaseline,
    GetMagTravelRefPoint,
    GetMagToTravelModel,
    GetErrorStats,
)
from travel_solver import TravelSolver
from classes.time_series import TimeSeries
from classes.runner import Runner, PlotSpec
from classes.log_config import attach_log_config, get_signal_config
from log_registry import resolve_log
from run_provenance import build_run_provenance
from evaluation_baselines import evaluation_steps

DEC_FREQ = 100 # Hz, for decimating data to speed up optimization
LP_FREQ = 20
SOLVER_LP_FREQ = 40

def main() -> None:
    log_filename = parse_args().log_filename
    out_dir = Path("backend/run_artifacts") / log_filename
    resolved_log = resolve_log(log_filename)
    if resolved_log.pipeline != "front":
        raise ValueError(f"{log_filename} is configured for the {resolved_log.pipeline!r} pipeline")
    log_path = resolved_log.require_csv()
    log_config = resolved_log.processing_config
    print(f"Loaded {log_filename} from {resolved_log.registry_path} with profiles {resolved_log.profiles}")
    provenance = build_run_provenance(resolved_log, pipeline="front")
    angle_signal_config = get_signal_config(log_config, "angle")


    # Load sensors (OOP edge)
    loaders: List[SensorLoader] = [
        AccelLoader(sensor_id="lis1", path=log_path),
        AccelLoader(sensor_id="lis2", path=log_path, scale=9.81 / 1000 * 1.0),
        GyroLoader(sensor_id="gyro1", path=log_path),
        GyroLoader(sensor_id="gyro2", path=log_path),
        MagLoader(path=log_path, lag=0, signal_config=get_signal_config(log_config, "mag")),
        LISMagLoader(path=log_path, lag=0, signal_config=get_signal_config(log_config, "mag_lis")),
        AngleLoader(
            path=log_path,
            lag=int(angle_signal_config.get("lag", -1)),
            lag_s=(
                float(angle_signal_config["lag_s"])
                if angle_signal_config.get("lag_s") is not None
                else None
            ),
            interpolate_bad=bool(angle_signal_config.get("interpolate_bad", True)),
            offset=int(angle_signal_config.get("offset", 0)),
            mark_bad_samples=bool(angle_signal_config.get("mark_bad_samples", True)),
            unwrap=bool(angle_signal_config.get("unwrap", True)),
            encoder_counts=int(angle_signal_config.get("encoder_counts", 4096)),
            allow_degenerate=True,
        ),
    ]

    ws: Workspace = {}
    attach_log_config(ws, log_config)
    for loader in loaders:
        ws.update(loader.load())

    # Define pipeline (functional core + fusion)
    steps: List[Step] = [
        # Look for sensor dropouts
        GetIMUDropoutMask(
            name="get_imu2_dropout_mask",
            inputs=("accel/lis2", "gyro/gyro2"),
            outputs=("imu_dropout_mask",),
            dec_freq=DEC_FREQ
        ),
        GetIMUDropoutMask(
            name="get_imu1_dropout_mask",
            inputs=("accel/lis1", "gyro/gyro1", "imu_dropout_mask"),
            outputs=("imu_dropout_mask",),
            dec_freq=DEC_FREQ
        ),

        FilterStep(
            name="lowpass_gyro1",
            inputs=("gyro/gyro1",),
            outputs=("gyro/lpf/gyro1",),
            plot_keys=("gyro/gyro1", "gyro/lpf/gyro1"),
            fc_hz=LP_FREQ,
            btype="low",
            dec_freq=DEC_FREQ,
        ),
        FilterStep(
            name="lowpass_gyro2",
            inputs=("gyro/gyro2",),
            outputs=("gyro/lpf/gyro2",),
            plot_keys=("gyro/gyro2", "gyro/lpf/gyro2"),
            fc_hz=LP_FREQ,
            btype="low",
            dec_freq=DEC_FREQ,
        ),
        # Get rotation matrix to align accelerometer data
        FilterStep(
            name="lowpass_lis1",
            inputs=("accel/lis1",),
            outputs=("accel/lpf/lis1",),
            plot_keys=("accel/lis1", "accel/lpf/lis1"),
            fc_hz=LP_FREQ,
            btype="low",
            dec_freq=DEC_FREQ,
        ),
        FilterStep(
            name="lowpass_lis2",
            inputs=("accel/lis2",),
            outputs=("accel/lpf/lis2",),
            plot_keys=("accel/lis2", "accel/lpf/lis2"),
            fc_hz=LP_FREQ,
            btype="low",
            dec_freq=DEC_FREQ,
        ),
        ChunkStep(
            name="chunk_lis1",
            inputs=("accel/lpf/lis1",),
            outputs=("accel_chunks/lis1",),
            chunk_t_s=0.25,
        ),
        ChunkStep(
            name="chunk_lis2",
            inputs=("accel/lpf/lis2",),
            outputs=("accel_chunks/lis2",),
            chunk_t_s=0.25,
        ),
        FilterChunkPairs(
            name="filter_pairs",
            inputs=("accel_chunks/lis1", "accel_chunks/lis2"),
            outputs=("filtered_pairs",)
        ),
        FilterColinearPairs(
            name="filter_colinear",
            inputs=("filtered_pairs",),
            outputs=("filtered_pairs_col", "lis1_chunks_filt", "lis2_chunks_filt")
        ),
        CorrectStaticOffset(
            name="correct_lis1_offset",
            inputs=("lis1_chunks_filt", "accel/lis1"),
            outputs=("lis1_chunks_filt", "accel/lis1"),
        ),
        CorrectStaticOffset(
            name="correct_lis2_offset",
            inputs=("lis2_chunks_filt", "accel/lis2"),
            outputs=("lis2_chunks_filt", "accel/lis2"),
        ),
        RotationFromPairs(
            name="accel_rot_from_pairs",
            inputs=("filtered_pairs_col",),
            outputs=("rotation_matrix",)
        ),

        # Get net acceleration between the sensors, find vector of travel, and project
        GetRelativeAccel(
            name="get_rel_accel",
            inputs=("accel/lis1", "accel/lis2", "rotation_matrix"),
            outputs=("accel/lis2_in_lis1", "accel/relative"),
            plot_keys=("accel/lis2_in_lis1", "accel/relative")
        ),
        FilterStep(
            name="lowpass_accelrel",
            inputs=("accel/relative",),
            outputs=("accel/lpf/relative",),
            fc_hz=LP_FREQ,
            btype="low",
            dec_freq=DEC_FREQ,
        ),
        GetAccelTravelVector(
            name="get_acc_trav_vec",
            inputs=("accel/lpf/relative",),
            outputs=("accel_trav_vec", "mags_vs_means",),
            plot_keys=(
                PlotSpec(kind="scatter", key="mags_vs_means"),
            )
        ),
        ProjectAccel(
            name="project_accel",
            inputs=("accel_trav_vec", "accel/relative",),
            outputs=("accel/proj",),
            plot_keys=("accel/proj",)
        ),
        FilterStep(
            name="highpass_accelproj",
            inputs=("accel/proj",),
            outputs=("accel/hp/proj",),
            fc_hz=1,
            btype="high",
        ),
        FilterStep(
            name="lowpass_accelproj",
            inputs=("accel/hp/proj",),
            outputs=("accel/lpfhp/proj",),
            fc_hz=LP_FREQ,
            btype="low",
            dec_freq=DEC_FREQ,
        ),
        FilterStep(
            name="lowpass_accelproj_solver",
            inputs=("accel/hp/proj",),
            outputs=("accel/lpfhp/proj/solver",),
            fc_hz=SOLVER_LP_FREQ,
            btype="low",
            dec_freq=DEC_FREQ,
        ),
        
        # Angle data to travel
        FilterStep(
            name="lowpass_angle",
            inputs=("angle",),
            outputs=("angle/lpf",),
            plot_keys=("angle","angle/lpf"),
            fc_hz=40,
            btype="low",
            dec_freq=DEC_FREQ,
        ),
        AngleToTravel(
            name="angle_to_travel",
            inputs=("angle/lpf",),
            outputs=("travel",),
        ),
        GetAccelError(
            name="accel_proj_error",
            inputs=("accel/lpfhp/proj", "travel"),
            outputs=(),
        ),
        FindBoringRegions(
            name="find_boring_regions",
            inputs=("travel",),
            outputs=("boring_regions", "active_mask", "boring_mask"),
            read_cache=True,
            min_region_len_samp=200,
            travel_delta_threshold=5,
            padding=10,
        ),

        # Magnetometer processing
        MagMagnitude(
            name="mag_magnitude",
            inputs=("mag",),
            outputs=("mag/norm",),
            plot_keys=("mag/norm",),
        ),
        FilterStep(
            name="lowpass_mag",
            inputs=("mag",),
            outputs=("mag/lpf",),
            plot_keys=("mag/lpf",),
            fc_hz=20,
            btype="low",
            dec_freq=DEC_FREQ,
        ),
        FilterStep(
            name="lowpass_mag_lis",
            inputs=("mag_lis",),
            outputs=("mag_lis/lpf",),
            plot_keys=("mag_lis/lpf",),
            fc_hz=20,
            btype="low",
            dec_freq=DEC_FREQ,
        ),
        FilterStep(
            name="lowpass_mag/norm",
            inputs=("mag/norm",),
            outputs=("mag/norm/lpf",),
            plot_keys=("mag/norm/lpf",),
            fc_hz=20,
            btype="low",
            dec_freq=DEC_FREQ,
        ),
        CorrectBadMag(
            name="find_bad_mag",
            inputs=("mag/lpf", "mag/norm/lpf", "imu_dropout_mask"),
            outputs=("mag/norm/corr/lpf", "mag/norm/bad_mask",)
        ),
        FindMagZVPoints(
            name="find_mag_zv_points",
            inputs=("mag/norm/corr/lpf",),
            outputs=("mag_zv_points",)
        ),

        # Fusion steps
        GetMagBaseline(
            name="get_mag_baseline",
            inputs=("mag/norm/corr/lpf", "accel/lpfhp/proj"),
            outputs=("mag_baseline",)
        ),
        GetMagToTravelModel(
            name="mag_to_travel_model",
            inputs=(
                "mag/norm/corr/lpf",
                "accel/lpfhp/proj",
                "mag/norm/bad_mask",
                "mag_zv_points",
                "mag_baseline"
                ),
            outputs=(
                "travel/mag_model",
                "travel/mag_model/adj",
                "mag_model_coeffs",
                "mag_model_offset_mm",
            )
        ),
        GetErrorStats(
            name="x_preds_stats",
            inputs=("travel/mag_model", "travel", "active_mask"),
            outputs=(),
            gt_thresh=0
        ),
        GetErrorStats(
            name="x_preds_adj_stats",
            inputs=("travel/mag_model/adj", "travel", "active_mask"),
            outputs=(),
            gt_thresh=0
        ),
        TravelSolver(
            name="travel_solver",
            inputs=(
                "accel/lpfhp/proj/solver", 
                "mag/norm/corr/lpf",
                "travel/mag_model",
                "mag_zv_points", 
                "mag_baseline",
            ),
            outputs=("travel/fusion1",),
            plot_keys=("travel/fusion1",),
            weight_overrides={"oob": 0.0},
        ),
        # Estimate slow nuisance states separately from their full-rate
        # application. The low-rate travel output is retained only for the
        # validated delta-lift comparison/fallback.
        MagNuisanceTravelCorrection(
            name="mag_nuisance_correction",
            inputs=(
                "mag/lpf",
                "gyro/lpf/gyro1",
                "mag/norm/corr/lpf",
                "mag_model_coeffs",
                "travel/fusion1",
            ),
            outputs=(
                "travel/solved/mag_nuisance/10hz",
                "mag/nuisance/body/10hz",
                "mag/nuisance/world/10hz",
                "mag/nuisance/xyz_path",
                "mag/nuisance/summary",
            ),
            plot_keys=("travel/solved/mag_nuisance/10hz",),
        ),
        MagNuisanceFullRateCorrection(
            name="mag_nuisance_full_rate",
            inputs=(
                "mag/lpf",
                "gyro/lpf/gyro1",
                "travel/fusion1",
                "travel/mag_model",
                "travel/solved/mag_nuisance/10hz",
                "mag/nuisance/body/10hz",
                "mag/nuisance/world/10hz",
                "mag/nuisance/xyz_path",
            ),
            outputs=(
                "travel/solved/mag_nuisance/delta_lifted",
                "travel/mag_nuisance/corrected",
                "mag/nuisance/corrected/norm",
            ),
            plot_keys=(
                "travel/solved/mag_nuisance/delta_lifted",
                "travel/mag_nuisance/corrected",
                "mag/nuisance/corrected/norm",
            ),
        ),
        GetMagBaseline(
            name="get_mag_nuisance_corrected_baseline",
            inputs=("mag/nuisance/corrected/norm", "accel/lpfhp/proj"),
            outputs=("mag/nuisance/corrected/baseline",),
        ),
        GetMagTravelRefPoint(
            name="get_mag_travel_ref_point",
            inputs=(
                "mag/nuisance/corrected/norm",
                "accel/lpfhp/proj",
                "mag/nuisance/corrected/baseline",
                "travel",
            ),
            outputs=("mag_travel_ref_point",),
            ref_mag_range=1875,
            min_ref_points=3,
        ),
        ApplyMagTravelRefPoint(
            name="apply_mag_travel_ref_point",
            inputs=(
                "travel/mag_nuisance/corrected",
                "mag/nuisance/corrected/norm",
                "accel/lpfhp/proj",
                "mag/norm/bad_mask",
                "mag_travel_ref_point",
                "mag_model_coeffs",
            ),
            outputs=("travel/mag_nuisance/corrected/adj",),
            plot_keys=("travel/mag_nuisance/corrected/adj",),
        ),
        TravelSolver(
            name="travel_solver_mag_nuisance",
            inputs=(
                "accel/lpfhp/proj/solver",
                "mag/nuisance/corrected/norm",
                "travel/mag_nuisance/corrected/adj",
                "mag_zv_points",
                "mag/nuisance/corrected/baseline",
            ),
            outputs=("travel/solved",),
            plot_keys=("travel/solved",),
            mag_prediction_bounds=(0, 200),
            weight_overrides={"travel_max": 200.0},
        ),
        GetErrorStats(
            name="x_preds_solver_mag_nuisance_delta_lifted",
            inputs=(
                "travel/solved/mag_nuisance/delta_lifted",
                "travel",
                "boring_mask",
            ),
            outputs=(),
            gt_thresh=0,
        ),
        GetErrorStats(
            name="x_preds_solver",
            inputs=("travel/fusion1", "travel", "active_mask"),
            outputs=(),
            gt_thresh=0
        ),
        GetErrorStats(
            name="x_preds_solver",
            inputs=("travel/fusion1", "travel", "active_mask"),
            outputs=(),
            gt_thresh=30
        ),
        GetErrorStats(
            name="x_preds_solver_mag_nuisance_fusion2",
            inputs=(
                "travel/solved",
                "travel",
                "boring_mask",
            ),
            outputs=(),
            gt_thresh=0,
        ),
    ]

    steps.extend(evaluation_steps("front", log_config))

    runner = Runner(out_dir=out_dir, write_cache=True, make_plots=False, provenance=provenance)
    ws = runner.run(ws, steps)

    # Example: access final result
    #print(ws.keys())
    #diff: TimeSeries = ws["accel/lpf/a"]
    #print("Final diff shape:", diff.x.shape)

def parse_args() -> Any:
    parser = ArgumentParser(description="Run suspension data processing pipeline")
    parser.add_argument("log_filename", type=str, default="log038", help="Name of log file (without .csv extension) to process")
    return parser.parse_args()

if __name__ == "__main__":
    main()
