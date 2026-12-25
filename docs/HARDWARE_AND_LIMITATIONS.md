# Hardware Scope & Limitations

## Pre-Hardware Status

- **Software & Offline Replay Only:** No physical sensors, edge SBCs, LoRa radios, PLCs, or mine-site telemetry links have been procured, calibrated, or field-tested in this release.
- **USB Bench Sketch (`deployment/bench/bench.ino` & `scripts/bench.py`):** Targets an Arduino Nano 33 BLE Sense Rev2 over 115200-baud USB serial at **1 Hz** (uptime, 3-axis acceleration, ambient temperature). Telemetry posted from `bench.py` is tagged `UNASSESSED` (`BENCH_*`). It is **not** capable of 50 kHz drill hydraulics (`300,000 B/s`) or 20.48 kHz motor vibration capture (`163,840 B/s`).

## Key Scientific & Engineering Limitations

1. **No Remaining Useful Life (RUL) Certification:** Predictive maintenance models perform fault classification, pitting risk screening, condition deviation scoring, or Weibull inspection-interval sizing (`81.30 h` ceiling for `R=0.90`). Validated field lead-time and failure-horizon cohorts are not available.
2. **PHM 2023 Powertrain External Cohort:** External blind test bursts lack confirmed ground-truth fault labels; motor risk scores should be treated as research screening signals rather than calibrated maintenance probabilities.
3. **Energy Optimization Scenarios:** Fuel savings and eco-speed fuel credits (`shift_inr_saved=None`, `shift_co2_avoided_kg=None`) represent uncalibrated scenario arithmetic pending site fuel-meter trials; ML fuel predictions are bounded to the 5 observed workbook strata.
4. **Resource Optimization Gains:** LP and OpenMines throughput comparisons apply strictly to the modeled 18-truck / 3-shovel simulation configuration.
5. **Security Posture:** The Django and FastAPI portals plus `research_demo` target loopback development/demonstration only (`127.0.0.1`).
