# System Architecture

SmartMine Edge AI-CPS is organized around a single shared Python domain package (`src/`), a Django web backend (`apps/backend/`), HTML frontend templates (`apps/frontend/`), optional FastAPI portals (`apps/fastapi_edge/`), standalone training scripts (`training/`), and an isolated 5-model loopback replay runtime (`deployment/research_demo/`).

## Subsystems

1. **Predictive Maintenance (`src/pm/`, `apps/backend/apps/pm/`):**
   - *CFG-42 Potash Centrifuge:* Causal 1-minute streaming baseline, 5-regime Huber equilibrium estimator, MAD Z-scores, 15-minute rolling persistence, quadratic contribution shares (`src/pm/cfg42_streaming_pipeline.py`).
   - *PHM 2022 Hydraulic Rock Drill:* 54-feature pressure waveform pipeline (`pin`, `pdmp`, `po` at 50 kHz) and LightGBM 11-class classifier (`src/pm/core/rock_drill_pipeline.py`, TreeSHAP local attributions).
   - *PHM 2023 Powertrain Vibration CBM:* 73/71-feature tri-axial acceleration + tachometer pipeline (20.48 kHz) with pitting risk screening, severity regression, and Weibull inspection interval calculation (`src/pm/vibration_prognostics.py`).
2. **Resource Optimization (`src/resource_optimization/`, `apps/backend/apps/resource_opt/`):**
   - *Haulage Cleaning & Parameter Estimation:* Capacity-aware cycle filtering and fleet timing statistics (`cleaning.py`, `estimator.py`).
   - *LP Flow Balancer:* `scipy` HiGHS linear program solving feasible truck allocation (`optimizer.py`).
   - *Discrete-Event Simulation & PM Integration:* SimPy and OpenMines adapters (`openmines_adapter.py`, `custom_dispatchers.py`) plus deterministic PM-to-RO health derating and shovel grounding contracts (`pm_integration.py`).
3. **Energy Scenario Modeling (`apps/backend/apps/energy/`):**
   - Observed-stratum LightGBM specific fuel consumption scenarios (`RTH136`, `MT96L`, `SKT105E`) with fail-closed unavailable handling and explicit heuristic separation outside observed support.

## Fail-Closed Data & Model Boundaries

- Missing datasets or corrupted inputs never fall back to synthetic readings (`dataset_streamer.py` returns `online=False`, `source_kind='UNAVAILABLE'`).
- Missing model binaries fail closed (`RuntimeError` / HTTP `503`).
- Unknown machine IDs or unassessed equipment health return `UNASSESSED` / `HOLD_UNASSESSED_HEALTH`.
- Telemetry ingestion enforces per-`(machine_id, is_simulated, channel)` timestamp monotonicity, boolean rejection, stale-gap warm-up resets, and atomic timestamp commits after inference succeeds.
