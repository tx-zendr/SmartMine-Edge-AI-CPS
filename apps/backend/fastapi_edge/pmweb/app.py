"""
SmartMine Edge AI-CPS: Predictive Maintenance (PM) Web Test Portal
===================================================================
FastAPI Application serving interactive diagnostics connected directly to:
1. Epiroc Hydraulic Percussion Rock Drill Diagnostics (PHM 2022) -> rock_drill_pipeline.joblib
2. 45 kW Induction Motor & Helical Reducer Vibration CBM (IEEE / PHM 2023) -> vibration_cbm_pipeline.joblib
3. Sulzer CFG-42 Industrial Dewatering Centrifuge (Nature SciData) -> cfg42_pipeline.joblib

Integrated via PredictiveMaintenanceRunner and production Joblib pipeline artifacts.
"""

import sys
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, Optional, List
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
import pandas as pd

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pm.inference.runner import PredictiveMaintenanceRunner, DEFAULT_OUTPUT_DIR
from src.pm.core.rock_drill_pipeline import RockDrillPipeline, FEATURE_NAMES_54
from src.pm.core.vibration_cbm_pipeline import VibrationCBMPipeline, VIBRATION_FEATURE_NAMES_73
from src.pm.core.cfg42_pipeline import CFG42Pipeline
from src.pm.inference_rock_drill import RockDrillInferenceEngine, CLASS_NAMES as RD_CLASS_NAMES, SUBSYSTEM_MAP as RD_SUBSYSTEM_MAP, ALERT_LEVEL_MAP as RD_ALERT_LEVEL_MAP
from src.pm.inference_vibration_cbm import VibrationCBMInferenceEngine
from src.pm.cfg42_streaming_pipeline import CFG42StreamingPipeline

app = FastAPI(
    title="SmartMine Edge AI-CPS - Predictive Maintenance Test Console",
    description="Interactive evaluation portal connected to production Joblib pipeline models.",
    version="2.0.0"
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
PRESETS_FILE = Path(__file__).resolve().parent / "sample_presets.json"

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Singleton PredictiveMaintenanceRunner backed by Joblib models
_pm_runner: Optional[PredictiveMaintenanceRunner] = None
_rock_drill_engine: Optional[RockDrillInferenceEngine] = None
_vibration_engine: Optional[VibrationCBMInferenceEngine] = None
_cfg42_pipeline: Optional[CFG42StreamingPipeline] = None


def get_pm_runner() -> PredictiveMaintenanceRunner:
    global _pm_runner
    if _pm_runner is None:
        _pm_runner = PredictiveMaintenanceRunner(models_dir=DEFAULT_OUTPUT_DIR, cache_models=True)
    return _pm_runner


# Backward compatibility helpers
def get_rock_drill_engine() -> RockDrillInferenceEngine:
    global _rock_drill_engine
    if _rock_drill_engine is None:
        _rock_drill_engine = RockDrillInferenceEngine(model_name="lightgbm_f1.joblib")
    return _rock_drill_engine


def get_vibration_engine() -> VibrationCBMInferenceEngine:
    global _vibration_engine
    if _vibration_engine is None:
        _vibration_engine = VibrationCBMInferenceEngine()
    return _vibration_engine


def get_cfg42_pipeline() -> CFG42StreamingPipeline:
    global _cfg42_pipeline
    if _cfg42_pipeline is None:
        _cfg42_pipeline = CFG42StreamingPipeline()
    return _cfg42_pipeline


# Subsystem & Condition maps for Rock Drill
RD_NAME_TO_ID = {v: k for k, v in RD_CLASS_NAMES.items()}


def make_fingerprint(obj: Any) -> str:
    """Computes a deterministic hex signature for any input dictionary or array."""
    if isinstance(obj, dict):
        summary = []
        for k, v in sorted(obj.items()):
            if isinstance(v, (list, np.ndarray)):
                v_len = len(v)
                v_first = round(float(v[0]), 3) if v_len > 0 else 0
                v_last = round(float(v[-1]), 3) if v_len > 0 else 0
                summary.append(f"{k}:{v_len}:{v_first}:{v_last}")
            elif isinstance(v, float):
                summary.append(f"{k}:{round(v, 4)}")
            else:
                summary.append(f"{k}:{v}")
        s = "|".join(summary)
    else:
        s = str(obj)
    return f"SIG-{abs(hash(s)) % 0xFFFFFF:06X}"


@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_path = TEMPLATES_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    return HTMLResponse(content=index_path.read_text(encoding="utf-8"))


@app.get("/api/presets")
async def get_presets():
    if not PRESETS_FILE.exists():
        return {"error": "Presets file not found"}
    with open(PRESETS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/api/models/status")
async def get_models_status():
    """Returns load status and metadata for all 3 Joblib production models."""
    artifacts = {
        "rock_drill": DEFAULT_OUTPUT_DIR / "rock_drill_pipeline.joblib",
        "vibration_cbm": DEFAULT_OUTPUT_DIR / "vibration_cbm_pipeline.joblib",
        "cfg42": DEFAULT_OUTPUT_DIR / "cfg42_pipeline.joblib"
    }
    status = {}
    runner = get_pm_runner()
    for name, p in artifacts.items():
        if p.exists():
            stat = p.stat()
            # Verify pipeline loads
            pipe = runner.get_pipeline(name)
            status[name] = {
                "loaded": True,
                "file_path": str(p),
                "file_size_bytes": stat.st_size,
                "file_size_human": f"{stat.st_size / 1024:.1f} KB" if stat.st_size < 1024*1024 else f"{stat.st_size / (1024*1024):.2f} MB",
                "last_modified": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
                "pipeline_class": pipe.__class__.__name__,
                "is_fitted": getattr(pipe, "is_fitted", True)
            }
        else:
            status[name] = {
                "loaded": False,
                "file_path": str(p),
                "error": "Model artifact file missing on disk"
            }
    return status


@app.post("/api/rock-drill/predict")
async def predict_rock_drill(payload: Dict[str, Any]):
    """Inference endpoint connected directly to rock_drill_pipeline.joblib."""
    try:
        runner = get_pm_runner()
        features = payload.get("features", payload)
        cycle_id = payload.get("cycle_id", "WEB_CYCLE_001")
        rig_id = payload.get("rig_id", "Epiroc_SmartROC_T45")

        if isinstance(features, list):
            if len(features) != len(FEATURE_NAMES_54):
                raise ValueError(f"Expected {len(FEATURE_NAMES_54)} feature values, got {len(features)}")
            features = dict(zip(FEATURE_NAMES_54, features))

        t0 = time.perf_counter()
        res = runner.predict("rock_drill", features)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        fault_name = res.get("fault_name", "NF_NoFault")
        cid = RD_NAME_TO_ID.get(fault_name, 1)
        conf = float(res.get("confidence", 0.99))
        alert_lvl = res.get("alert_level", RD_ALERT_LEVEL_MAP.get(cid, "Normal"))
        subsystem, rationale, action = RD_SUBSYSTEM_MAP.get(
            cid, ("Hydraulic Percussion System", "Monitored condition.", "Check equipment.")
        )

        probs = res.get("probabilities", {})
        # Map class probabilities
        class_probs = {}
        for i, cname in RD_CLASS_NAMES.items():
            prob_val = probs.get(str(i - 1), probs.get(str(i), probs.get(cname, 0.0001)))
            class_probs[cname] = float(prob_val)

        sorted_probs = sorted(class_probs.values())
        margin = float(sorted_probs[-1] - sorted_probs[-2]) if len(sorted_probs) > 1 else conf

        sig_hash = make_fingerprint(features)

        response_payload = {
            "telemetry_metadata": {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "sampling_rate_hz": 50000
            },
            "classifier_inference": {
                "predicted_class_id": cid,
                "predicted_condition": fault_name,
                "confidence_score": round(conf, 4),
                "confidence_margin": round(margin, 4),
                "inference_latency_ms": round(latency_ms, 2)
            },
            "condition_alert": {
                "alert_level": alert_lvl,
                "subsystem_affected": subsystem,
                "operational_rationale": rationale,
                "recommended_action": action
            },
            "class_probabilities": {k: round(v, 4) for k, v in class_probs.items()},
            "status": "success",
            "backend_connected": True,
            "inference_source": "LIVE_JOBLIB_MODEL",
            "model_artifact": "rock_drill_pipeline.joblib",
            "input_fingerprint": sig_hash,
            "server_timestamp": datetime.now(timezone.utc).isoformat(),
            "raw_pipeline_output": res
        }
        return json.loads(json.dumps(response_payload, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else str(x)))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/vibration/predict")
async def predict_vibration(payload: Dict[str, Any]):
    """Inference endpoint connected directly to vibration_cbm_pipeline.joblib."""
    try:
        runner = get_pm_runner()
        features = payload.get("features", payload)

        if isinstance(features, list):
            if len(features) != len(VIBRATION_FEATURE_NAMES_73):
                raise ValueError(f"Expected {len(VIBRATION_FEATURE_NAMES_73)} feature values, got {len(features)}")
            features = dict(zip(VIBRATION_FEATURE_NAMES_73, features))

        t0 = time.perf_counter()
        res = runner.predict("vibration_cbm", features)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        p_risk = float(res.get("risk_score", 0.0))
        sev_score = float(res.get("degradation_severity", 0.0))
        hi = round(float(np.clip(1.0 - (sev_score / 10.0), 0.0, 1.0)), 4)
        cbm_hours = float(res.get("cbm_interval_hours", 81.30))

        # Action 4.1: Operational Defect Stage Classification & Severity Demarcation
        if sev_score < 1.0 and p_risk < 0.75:
            defect_stage = "Healthy"
            rec = "Nominal gear tooth surface integrity. Powertrain vibration and gear mesh harmonics nominal."
            action_tier = "TIER-1: NORMAL RUN"
        elif sev_score < 3.0 and p_risk < 0.85:
            defect_stage = "Incipient Pitting"
            rec = "Early micro-pitting fatigue on pitch line. Increase vibration sampling frequency and schedule acoustic audit."
            action_tier = "TIER-2: CONDITION MONITOR"
        elif sev_score < 6.0:
            defect_stage = "Moderate Pitting"
            rec = "Progressive gear tooth pitting micro-impacts observed. Schedule corrective inspection in planned maintenance window."
            action_tier = "TIER-3: PLANNED MAINTENANCE"
        else:
            defect_stage = "Severe Spalling"
            rec = "Severe tooth macropitting or impending spalling failure. Immediately de-rate or halt conveyor drive reducer for urgent overhaul."
            action_tier = "TIER-4: IMMEDIATE INTERVENTION"

        sig_hash = make_fingerprint(features)

        response_payload = {
            "p_risk": round(p_risk, 4),
            "severity_score": round(sev_score, 2),
            "defect_stage": defect_stage,
            "prognostic_status": "OPERATIONAL_DIAGNOSTICS_ONLY",
            "health_index": hi,
            "t_cbm_maintenance_hours": round(cbm_hours, 1),
            "action_tier": action_tier,
            "recommendation": rec,
            "status": "success",
            "backend_connected": True,
            "inference_source": "LIVE_JOBLIB_MODEL",
            "model_artifact": "vibration_cbm_pipeline.joblib",
            "input_fingerprint": sig_hash,
            "inference_latency_ms": round(latency_ms, 2),
            "server_timestamp": datetime.now(timezone.utc).isoformat(),
            "raw_output": res
        }
        return json.loads(json.dumps(response_payload, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else str(x)))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/cfg42/predict")
async def predict_cfg42(payload: Dict[str, Any]):
    """Inference endpoint connected directly to cfg42_pipeline.joblib."""
    try:
        runner = get_pm_runner()
        obs = {
            "Torque": float(payload.get("Torque", 60.0)),
            "Vibration": float(payload.get("Vibration", 3.0)),
            "Bearing_Temp_SolidEnd": float(payload.get("Bearing_Temp_SolidEnd", 48.0)),
            "Bearing_Temp_LiquidEnd": float(payload.get("Bearing_Temp_LiquidEnd", 45.0)),
            "timestamp": payload.get("timestamp")
        }

        # Clear historical rolling buffer for interactive test console calls so outputs immediately reflect the selected input
        if payload.get("reset_buffer", True):
            pipe = runner.get_pipeline("cfg42")
            if hasattr(pipe, "history_buffer"):
                pipe.history_buffer.clear()

        t0 = time.perf_counter()
        res = runner.predict("cfg42", obs)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        state = res.get("state", "Normal")
        regime = res.get("regime", "Normal_Production")
        cds_15m = float(res.get("cds_15m", 0.0))
        health_index = round(float(np.clip(1.0 - (cds_15m / 10.0), 0.0, 1.0)), 3)

        expected_vibe = round(float(res.get("expected_vibration", 3.0)), 2)
        expected_torque = round(float(res.get("expected_torque", 60.0)), 2)

        sig_hash = make_fingerprint(obs)

        response_payload = {
            "condition_state": state,
            "regime": regime,
            "health_index": health_index,
            "expected_values": {
                "expected_Vibration": expected_vibe,
                "expected_Torque": expected_torque
            },
            "cds_persist_15m": round(cds_15m, 3),
            "z_scores": res.get("z_scores", {}),
            "alert_level": res.get("alert_level", "Normal"),
            "status": "success",
            "backend_connected": True,
            "inference_source": "LIVE_JOBLIB_MODEL",
            "model_artifact": "cfg42_pipeline.joblib",
            "input_fingerprint": sig_hash,
            "inference_latency_ms": round(latency_ms, 2),
            "server_timestamp": datetime.now(timezone.utc).isoformat(),
            "raw_output": res
        }
        return json.loads(json.dumps(response_payload, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else str(x)))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/{module}/explain")
async def explain_module(module: str, payload: Dict[str, Any]):
    """Explainability endpoint returning local TreeSHAP / attribution shares from Joblib models."""
    try:
        runner = get_pm_runner()
        features = payload.get("features", payload)
        top_k = int(payload.get("top_k", 5))
        expl = runner.explain(module, features, top_k=top_k)
        return json.loads(json.dumps(expl, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else str(x)))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/rock-drill/validate")
async def validate_rock_drill():
    """Runs validation against official held-out Units 7 & 8 using rock_drill_pipeline.joblib."""
    try:
        runner = get_pm_runner()
        val_res = runner.validate_module("rock_drill")
        return json.loads(json.dumps(val_res, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else str(x)))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/rock-drill/test")
async def test_rock_drill():
    """Runs official test evaluation on Unit 3 using rock_drill_pipeline.joblib."""
    try:
        runner = get_pm_runner()
        test_df = runner.test_module("rock_drill")
        summary = {
            "model_artifact": "rock_drill_pipeline.joblib",
            "total_test_cycles": len(test_df),
            "mean_confidence": float(test_df["confidence"].mean()),
            "predicted_distribution": test_df["predicted_fault"].value_counts().to_dict(),
            "sample_predictions": test_df.head(10).to_dict(orient="records")
        }
        return json.loads(json.dumps(summary, default=str))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/vibration/test")
async def test_vibration():
    """Runs official test evaluation on 800 blind test bursts using vibration_cbm_pipeline.joblib."""
    try:
        runner = get_pm_runner()
        test_df = runner.test_module("vibration_cbm")
        summary = {
            "model_artifact": "vibration_cbm_pipeline.joblib",
            "total_test_bursts": len(test_df),
            "mean_failure_risk_probability": float(test_df["failure_risk_probability"].mean()),
            "high_risk_burst_count": int((test_df["failure_risk_probability"] >= 0.50).sum()),
            "mean_predicted_severity": float(test_df["predicted_severity"].mean()),
            "mean_cbm_interval_hours": float(test_df["cbm_interval_hours"].mean()),
            "sample_predictions": test_df.head(10).to_dict(orient="records")
        }
        return json.loads(json.dumps(summary, default=str))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8001, reload=True)
