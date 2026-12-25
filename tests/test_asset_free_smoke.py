"""
Asset-Free Smoke Suite for SmartMine Edge AI-CPS
=================================================
Verifies core deterministic pipelines and fail-closed missing-asset behavior
without requiring private datasets or serialized model checkpoints on disk.
"""

from datetime import datetime, timezone
from pathlib import Path
import pytest

from src.pm.cfg42_streaming_pipeline import CFG42StreamingPipeline
from src.pm.inference.runner import PredictiveMaintenanceRunner
from src.resource_optimization.optimization.optimizer import FleetCapacityLPOptimizer
from src.resource_optimization.pm_integration import PMROIntegrationManager

pytestmark = pytest.mark.smoke


def test_cfg42_streaming_smoke_without_assets():
    pipe = CFG42StreamingPipeline()
    out = pipe.process_observation({
        "timestamp": "2026-01-01T00:00:00Z",
        "Torque": 72.5,
        "Vibration": 0.62,
        "Bearing_Temp_SolidEnd": 66.4,
        "Bearing_Temp_LiquidEnd": 60.8,
    })
    assert out["status"] == "VALID"
    assert out["regime"] == "Normal_Production"
    assert out["monitoring_state"] in {"NORMAL", "WATCH", "WARNING", "HIGH", "Normal", "Watch", "Warning", "High"}


def test_missing_model_assets_fail_closed(tmp_path: Path):
    runner = PredictiveMaintenanceRunner(models_dir=tmp_path / "absent_models")
    for mod in ("rock_drill", "vibration_cbm", "cfg42"):
        with pytest.raises(FileNotFoundError):
            runner.get_pipeline(mod)


def test_lp_optimizer_and_pm_ro_contract_smoke():
    lp = FleetCapacityLPOptimizer(
        nominal_payload_tonnes=10.0,
        shovel_service_rates_per_hr=[6.0, 6.0],
        cycle_times_min=[60.0, 60.0],
    )
    res = lp.solve(num_trucks=4)
    assert res["success"] is True
    assert sum(res["target_trip_ratios"]) == pytest.approx(1.0, rel=1e-4)

    mgr = PMROIntegrationManager(enabled=True)
    ok = mgr.ingest_prediction(
        source_asset_id="TRK-01-MTR",
        health_index=0.20,
        p_risk=0.92,
        severity_score=8.5,
        defect_stage="Severe Spalling",
        timestamp=datetime.now(timezone.utc),
        sequence_num=1,
    )
    assert ok is True
    assert mgr.get_truck_constraint("TRK-01").is_grounded is True
