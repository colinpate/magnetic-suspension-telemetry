# Self-calibrating mountain-bike suspension travel sensing

Reproduction data and code for the front-fork suspension telemetry paper. The dataset contains 42 recordings from five installations. The offline pipeline learns a magnetic calibration for each recording and fuses it with relative inertial motion. The AS5600 linkage provides the reference travel used for scoring.

## Reproduce the results

Use Python 3.13 (tested with 3.13.2), Git on the system path, and a writable working directory. Run from the release root on macOS or Linux.

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

The first run processes every CSV, then runs the scoring, zero-velocity study, calibration-transfer sweep and Tyee sensitivity test. Allow several GB of free disk space for the generated caches and trials. Run the same command to resume after interruption. Pipeline caches live under `backend/run_artifacts/`, and `work/` holds statistics, transfer trials and the separate Tyee replay. To repeat a clean run, begin from a fresh copy of the release.

| Paper result | Output under `results/` |
|---|---|
| Table I. Recordings, evaluated duration and reference travel variability | `table-validation-setups.csv` |
| Table II. Magnetic zero-velocity candidates versus circular-shift and random controls | `table-zv-reference-motion.csv` |
| Table III. End-to-end travel error by setup | `table-end-to-end-performance.csv` |
| Table IV. Pipeline stages and baselines | `methods/table-method-comparison.csv` |
| Figure 3. Directed cross-setup transfer penalties | `transfer/fig-cross-setup-transfer-matrix.pdf` |
| Figure 4. Magnetic calibration and example travel trace | `fig-magnetic-calibration-example.pdf` |
| Median recording duration and travel-bin coverage | `recording-coverage.txt` |
| Static reference-linkage check | `encoder-static-check.txt` |
| Bump anchor versus percentile fallback | `paired-offset-bias-by-log.csv` |
| Tyee low-travel error and post-hoc 1.5 G training threshold | `tyee-by-recording.csv` |

Figures 1 and 2 are hand-authored and supplied in `diagrams/`. The [static linkage measurements](experiments/encoder_test/encoder_test_1.csv) give 20 paired pivot-to-pivot distances and AS5600 counts. The [analysis](experiments/encoder_test/analyze.py) uses the 125 mm linkage arm and anchors the angle offset at the maximum measured separation. It accounts for encoder wraparound and compares the predicted distances with the bench measurements.

## Recordings and evaluation

`cohort.toml` pins the recording IDs, setup groups and transfer protocol. `logs/registry.toml` maps IDs to CSV paths and holds the processing profiles and recording-specific overrides. The 385.1 MB of CSVs are the pipeline inputs. Each selected Slayer segment and the truncated Tyee recording is supplied directly.

| Installation | Recordings |
|---|---:|
| Specialized Stumpjumper | 11 |
| Transition TR11 2024 | 6 |
| Transition TR11 2025 | 14 |
| Rocky Mountain Slayer | 7 |
| Propain Tyee 6 | 4 |

The CSVs contain pod time, sample sequence, sprung and unsprung acceleration and angular velocity, magnetic field, reference encoder counts and temperature. Channel names and scaling are defined in `read_binary.py` and `backend/classes/sensor_loader.py`. Reference conversion and sensor alignment settings are in the registry.

Tables I, III and IV use the common evaluation mask. Table IV first summarizes recordings within each setup, then gives the five setups equal weight. Table II compares magnetic extrema to count-matched controls using the 20 Hz reference and ten seeded control trials. Figure 3 evaluates every ordered pair of recordings for each of three trainers. Its plotted self-supervised transfer penalty is the change in offset-aligned RMSE relative to fitting the target recording itself. The supervised oracles are evaluation controls. Figure 4 uses a three-second interval from `log-0058`.

The bump-anchor comparison replays the production offset step and forces the percentile fallback on the same samples. It summarizes paired changes in absolute bias for recordings that used a bump anchor. The Tyee replay runs in a separate work directory. It sets the training minimum to 1500 mG, reproducing the original sensitivity test. That value also initializes the magnetic fit. The main tables use the production pipeline.

## Recorder firmware

`firmware/nrf52840/` contains the recorder, shared board drivers, bench bring-up application and USB receiver. The recorder targets the Seeed XIAO nRF52840 using Nordic nRF Connect SDK v3.4.0. Firmware compilation and hardware are optional for analysis of the supplied recordings. In a shell configured for that SDK, run from the release root:

```sh
west build -b xiao_ble/nrf52840 firmware/nrf52840/recorder -d build/recorder
```

See the [recorder documentation](firmware/nrf52840/recorder/README.md) for the flash layout, sensor configuration and CMake build, and the [receiver guide](firmware/nrf52840/recorder/host/README.md) for downloading new recordings.
