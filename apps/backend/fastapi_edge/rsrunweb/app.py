"""
SmartMine Edge AI-CPS: Resource Optimization (RO) Web Test Portal
==================================================================
FastAPI Application serving interactive simulation & optimization testing for:
1. Empirical Telemetry Cleaning & Bounds Validation
2. SciPy HiGHS LP Fleet Capacity Flow Balancer
3. OpenMines 0.2.0 Discrete-Event Simulation Benchmarking
4. Multi-Replication Monte Carlo Uncertainty Evaluation
"""

import sys
import json
import time
from pathlib import Path
from typing import Dict, Any, Optional, List
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
import pandas as pd

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.resource_optimization.data_pipeline import HaulageDataCleaner
from src.resource_optimization.parameter_estimation import EmpiricalParameterEstimator
from src.resource_optimization.simulation_adapter import (
    OpenMinesConfigGenerator,
    OpenMinesSimulatorAdapter,
    DedicatedBaselineDispatcher,
    DynamicShortestQueueDispatcher,
    LPGuidedRateDispatcher
)
from src.resource_optimization.optimization import FleetCapacityLPOptimizer, SimulationOptimizationEngine

app = FastAPI(
    title="SmartMine Edge AI-CPS - Resource Optimization Test Console",
    description="Interactive evaluation portal for empirical cleaning, LP flow balancing, and OpenMines simulation benchmarks.",
    version="1.0.0"
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
EXP_HISTORY_FILE = REPO_ROOT / "outputs" / "openmines_runs" / "openmines_experiment_history.csv"

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_path = TEMPLATES_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    return HTMLResponse(content=index_path.read_text(encoding="utf-8"))


@app.post("/api/clean-record")
async def test_clean_record(payload: Dict[str, Any]):
    """Tests empirical telemetry cleaning and boundary validation rules."""
    try:
        truck_id = str(payload.get("truck_id", "TR-01"))
        model = str(payload.get("model", "KOM 930E-4SE"))
        raw_payload = float(payload.get("payload_tonnes", 315.0))
        elev_diff = float(payload.get("elevation_gain_m", 160.0))

        cleaner = HaulageDataCleaner()
        is_overflow = (raw_payload >= 60000.0)
        is_zero = (raw_payload <= 0.0)
        is_service = (model == "KOM HD1500T")
        is_in_bounds = (100.0 <= raw_payload <= 550.0)

        status = "VALID"
        anomalies = []
        if is_overflow:
            status = "INVALID_INTEGER_OVERFLOW"
            anomalies.append("Payload matches 16-bit integer overflow artifact (>= 60,000t)")
        elif is_zero:
            status = "INVALID_ZERO_PAYLOAD"
            anomalies.append("Payload is zero or negative (empty tare run)")
        elif is_service:
            status = "EXCLUDED_SERVICE_TRUCK"
            anomalies.append("KOM HD1500T is a non-production service truck")
        elif not is_in_bounds:
            status = "OUT_OF_BOUNDS"
            anomalies.append("Payload outside physical structural limits [100t, 550t]")

        return {
            "status": status,
            "is_valid_cycle": (status == "VALID"),
            "truck_id": truck_id,
            "model": model,
            "raw_payload_tonnes": raw_payload,
            "sanitized_payload_tonnes": raw_payload if status == "VALID" else None,
            "elevation_gain_m": elev_diff,
            "anomalies_detected": anomalies,
            "cleaning_rule_matched": "ISO-Mining-16Bit-Clean" if is_overflow else "Standard-Audit"
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/lp-optimize")
async def run_lp_optimization(payload: Dict[str, Any]):
    """Tests the SciPy HiGHS LP flow balancing engine."""
    try:
        num_trucks = int(payload.get("num_trucks", 18))
        avail = payload.get("availability_vector", [1.0, 1.0, 1.0])
        caps = payload.get("shovel_capacities")  # e.g. [15.0, 15.0, 15.0]
        cycle_times = payload.get("cycle_times_min")  # e.g. [24.0, 29.0, 34.0]
        nominal_payload = payload.get("payload_tonnes")

        optimizer = FleetCapacityLPOptimizer()
        res = optimizer.solve(
            num_trucks=num_trucks,
            availability_vector=avail,
            shovel_service_rates_per_hr=caps,
            cycle_times_min=cycle_times,
            nominal_payload_tonnes=nominal_payload
        )
        return res
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))



@app.post("/api/run-simulation")
async def run_simulation(payload: Dict[str, Any]):
    """Runs live OpenMines 0.2.0 discrete-event simulation benchmark."""
    try:
        sim_time = int(payload.get("sim_time_minutes", 60))
        policy_name = payload.get("policy", "LP_Guided_Flow_Balancing")
        truck_counts = payload.get("truck_counts", {"CAT 797F": 4, "KOM 930E-4SE": 10, "KOM 980E": 4})

        config_gen = OpenMinesConfigGenerator("Web_Interactive_Mine")
        cfg = config_gen.build_config(truck_counts=truck_counts, sim_time_minutes=sim_time)

        # Select dispatcher
        if policy_name == "Dedicated_Baseline":
            dispatcher = DedicatedBaselineDispatcher()
        elif policy_name == "Dynamic_Shortest_Queue":
            dispatcher = DynamicShortestQueueDispatcher()
        else:
            lp_opt = FleetCapacityLPOptimizer()
            lp_res = lp_opt.solve(num_trucks=sum(truck_counts.values()))
            dispatcher = LPGuidedRateDispatcher(target_trip_ratios=lp_res.get("target_trip_ratios"))

        adapter = OpenMinesSimulatorAdapter()
        t0 = time.time()
        sim_metrics = adapter.run_simulation(dispatcher, cfg)
        elapsed = time.time() - t0

        sim_metrics["execution_time_sec"] = round(elapsed, 2)
        sim_metrics["policy_tested"] = policy_name
        return sim_metrics
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/run-replications")
async def run_replications(payload: Dict[str, Any]):
    """Executes multi-replication Monte Carlo study across candidate dispatchers."""
    try:
        reps = int(payload.get("replications", 3))
        sim_time = int(payload.get("sim_time_minutes", 60))
        truck_counts = payload.get("truck_counts", {"CAT 797F": 3, "KOM 930E-4SE": 6})

        config_gen = OpenMinesConfigGenerator("Web_Replication_Study")
        adapter = OpenMinesSimulatorAdapter()
        engine = SimulationOptimizationEngine(config_gen, adapter)

        study_res = engine.run_replicated_study(
            replications=reps,
            truck_counts=truck_counts,
            sim_time_minutes=sim_time
        )
        return study_res
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/benchmarks")
async def get_benchmarks():
    """Returns persistent benchmark run history."""
    if not EXP_HISTORY_FILE.exists():
        return {"data": []}
    df = pd.read_csv(EXP_HISTORY_FILE)
    return {"data": df.to_dict(orient="records")}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8002, reload=True)
