"""
Integration Test Suite for PM-to-RO CPS Integration Layer.
===========================================================
Specification: SPEC-CPS-PMRO-001 (docs/DATA_AND_MODEL_CONTRACTS.md)
Module: tests.test_pm_ro_integration

Verifies all 10 mandatory integration scenarios:
1. Healthy equipment remains eligible under existing RO rules.
2. Equipment flagged for maintenance receives configured dispatch restrictions.
3. High-risk equipment is grounded according to approved policy.
4. Unknown equipment identifiers are rejected or safely handled.
5. Missing, stale, invalid, and unavailable PM predictions are handled explicitly.
6. Duplicate or out-of-order predictions do not corrupt equipment state.
7. PM-derived constraints do not override mandatory RO availability constraints.
8. Original RO behavior remains unchanged when integration is disabled.
9. Integrated simulation results are reproducible with fixed seeds.
10. Decision logs contain complete traceability and forensic audit records.
"""

import math
import random
import pytest

pytestmark = pytest.mark.smoke
from datetime import datetime, timezone, timedelta

from src.resource_optimization.pm_integration import (
    PMROIntegrationManager,
    EquipmentMapper,
    PMPredictionPayload,
    DataFreshnessValidator,
    UnknownEquipmentPolicy,
    MissingDataPolicy,
    UnknownEquipmentError,
    InvalidTelemetryError,
    EquipmentCategory
)


@pytest.fixture
def manager():
    mgr = PMROIntegrationManager(
        enabled=True,
        unknown_policy=UnknownEquipmentPolicy.SAFE_FALLBACK,
        missing_policy=MissingDataPolicy.NEUTRAL_DEFAULT,
        max_staleness_seconds=1800.0  # 30 min
    )
    return mgr


@pytest.fixture
def now_utc():
    return datetime.now(timezone.utc)


def test_01_healthy_equipment_remains_eligible(manager, now_utc):
    """Scenario 1: Healthy equipment remains eligible under existing RO rules."""
    res_trk = manager.ingest_prediction(
        source_asset_id="TRK-01-MTR",
        health_index=0.98,
        p_risk=0.04,
        severity_score=0.2,
        defect_stage="Healthy",
        iso_zone="Zone A",
        action_tier="TIER-1: NORMAL RUN",
        confidence=0.99,
        timestamp=now_utc,
        sequence_num=1
    )
    assert res_trk is True

    res_shv = manager.ingest_prediction(
        source_asset_id="SH001-HOIST",
        health_index=0.95,
        p_risk=0.06,
        severity_score=0.4,
        defect_stage="Healthy",
        iso_zone="Zone A",
        confidence=0.97,
        timestamp=now_utc,
        sequence_num=1
    )
    assert res_shv is True

    # Check Truck Constraints
    trk_c = manager.get_truck_constraint("TRK-01")
    assert trk_c.payload_derate_pct == 0.0
    assert trk_c.effective_payload_tons == 360.0
    assert trk_c.speed_factor == 1.0
    assert trk_c.max_elevation_allowed_m == 250.0
    assert trk_c.is_grounded is False
    assert trk_c.route_status == "PERMITTED_ALL_ROUTES"

    # Check Shovel Availability
    shv_avail = manager.get_shovel_availability("SH001", mandatory_ro_availability=1.0)
    assert shv_avail == 1.0

    # Route evaluation: Permit full steep ramp haul
    eval_res = manager.evaluate_route_dispatch("TRK-01", "SH001", bench_elevation_m=120.0)
    assert eval_res["permitted"] is True
    assert eval_res["status"] == "APPROVED"


def test_02_maintenance_flagged_equipment_restricted(manager, now_utc):
    """Scenario 2: Equipment flagged for maintenance receives configured restrictions."""
    # 1. Incipient Pitting (Zone B) -> 10% derate, <=80m elevation lift
    manager.ingest_prediction(
        source_asset_id="TRK-02-MTR",
        health_index=0.82,
        p_risk=0.25,
        severity_score=2.1,
        defect_stage="Incipient Pitting",
        iso_zone="Zone B",
        confidence=0.92,
        timestamp=now_utc,
        sequence_num=1
    )
    c_b = manager.get_truck_constraint("TRK-02")
    assert c_b.payload_derate_pct == 10.0
    assert c_b.effective_payload_tons == 324.0
    assert c_b.max_elevation_allowed_m == 80.0
    assert c_b.is_grounded is False
    assert c_b.route_status == "PERMITTED_DERATED"

    # Steep ramp dispatch rejected (>80m), shallow ramp approved (45m)
    steep_eval = manager.evaluate_route_dispatch("TRK-02", "SH001", bench_elevation_m=110.0)
    assert steep_eval["permitted"] is False
    assert steep_eval["status"] == "PROHIBITED_RAMP_GRADIENT_EXCEEDED"

    shallow_eval = manager.evaluate_route_dispatch("TRK-02", "SH001", bench_elevation_m=45.0)
    assert shallow_eval["permitted"] is True

    # 2. Moderate Pitting (Zone C) -> 20% derate, <=50m elevation lift
    manager.ingest_prediction(
        source_asset_id="TRK-03-MTR",
        health_index=0.55,
        p_risk=0.55,
        severity_score=4.8,
        defect_stage="Moderate Pitting",
        iso_zone="Zone C",
        confidence=0.88,
        timestamp=now_utc,
        sequence_num=1
    )
    c_c = manager.get_truck_constraint("TRK-03")
    assert c_c.payload_derate_pct == 20.0
    assert pytest.approx(c_c.effective_payload_tons, 0.1) == 290.4
    assert c_c.max_elevation_allowed_m == 50.0
    assert c_c.speed_factor == 0.85

    # 3. Shovel Moderate Pitting -> Service availability derate to 0.65
    manager.ingest_prediction(
        source_asset_id="SH002-HOIST",
        health_index=0.52,
        p_risk=0.58,
        severity_score=4.9,
        defect_stage="Moderate Pitting",
        iso_zone="Zone C",
        timestamp=now_utc,
        sequence_num=1
    )
    shv_avail_c = manager.get_shovel_availability("SH002", mandatory_ro_availability=1.0)
    assert shv_avail_c == 0.65


def test_03_high_risk_equipment_grounded(manager, now_utc):
    """Scenario 3: High-risk equipment is handled according to approved grounding policy."""
    manager.ingest_prediction(
        source_asset_id="TRK-04-MTR",
        health_index=0.22,
        p_risk=0.92,
        severity_score=8.5,
        defect_stage="Severe Spalling",
        iso_zone="Zone D",
        action_tier="TIER-4: IMMEDIATE INTERVENTION",
        confidence=0.96,
        timestamp=now_utc,
        sequence_num=1
    )
    c_grounded = manager.get_truck_constraint("TRK-04")
    assert c_grounded.payload_derate_pct == 100.0
    assert c_grounded.effective_payload_tons == 0.0
    assert c_grounded.speed_factor == 0.0
    assert c_grounded.is_grounded is True
    assert c_grounded.route_status == "GROUNDED_EMERGENCY_OVERHAUL"

    eval_grounded = manager.evaluate_route_dispatch("TRK-04", "SH001", bench_elevation_m=20.0)
    assert eval_grounded["permitted"] is False
    assert eval_grounded["status"] == "PROHIBITED_GROUNDED"
    assert eval_grounded["recommended_action"] == "DIVERT_TO_MAINTENANCE_BAY"

    manager.ingest_prediction(
        source_asset_id="SH003-HYD",
        health_index=0.18,
        p_risk=0.95,
        severity_score=9.1,
        defect_stage="Severe Spalling",
        timestamp=now_utc,
        sequence_num=1
    )
    shv_grounded = manager.get_shovel_availability("SH003", mandatory_ro_availability=1.0)
    assert shv_grounded == 0.0


def test_04_unknown_equipment_identifiers_handled(manager):
    """Scenario 4: Unknown equipment identifiers are rejected or safely handled."""
    strict_manager = PMROIntegrationManager(unknown_policy=UnknownEquipmentPolicy.REJECT)
    with pytest.raises(UnknownEquipmentError):
        strict_manager.ingest_prediction(
            source_asset_id="UNKNOWN_PHANTOM_RIG_99",
            health_index=0.50
        )

    res = manager.ingest_prediction(
        source_asset_id="UNKNOWN_HAULER_404",
        health_index=0.30
    )
    assert res is False


def test_05_missing_stale_invalid_predictions_handled(manager, now_utc):
    """Scenario 5: Missing, stale, invalid, and unavailable PM predictions handled explicitly."""
    state_unmon = manager.state_store.get_state("TRK-18")
    assert state_unmon.state_status == "UNMONITORED"
    assert state_unmon.mean_confidence == 0.50

    stale_time = now_utc - timedelta(minutes=45)
    manager.ingest_prediction(
        source_asset_id="TRK-05-MTR",
        health_index=0.98,
        defect_stage="Healthy",
        timestamp=stale_time,
        sequence_num=1
    )
    state_stale = manager.state_store.get_state("TRK-05", reference_time=now_utc)
    assert state_stale.is_stale is True
    c_stale = manager.get_truck_constraint("TRK-05", reference_time=now_utc)
    assert c_stale.payload_derate_pct == 10.0
    assert "staleness" in c_stale.decision_reason.lower()

    with pytest.raises(InvalidTelemetryError):
        PMPredictionPayload(
            source_asset_id="TRK-06-MTR",
            health_index=float("nan")
        )


def test_06_duplicate_and_out_of_order_protection(manager, now_utc):
    """Scenario 6: Duplicate or out-of-order predictions do not corrupt equipment state."""
    t1 = now_utc
    t2 = now_utc + timedelta(seconds=10)
    t_replayed = now_utc - timedelta(seconds=30)

    ok1 = manager.ingest_prediction(
        source_asset_id="TRK-07-MTR",
        health_index=0.85,
        defect_stage="Incipient Pitting",
        timestamp=t1,
        sequence_num=10
    )
    assert ok1 is True
    assert manager.state_store.get_state("TRK-07").worst_health_index == 0.85

    dup = manager.ingest_prediction(
        source_asset_id="TRK-07-MTR",
        health_index=0.50,
        timestamp=t1,
        sequence_num=10
    )
    assert dup is False
    assert manager.state_store.get_state("TRK-07").worst_health_index == 0.85

    ooo = manager.ingest_prediction(
        source_asset_id="TRK-07-MTR",
        health_index=0.20,
        timestamp=t_replayed,
        sequence_num=8
    )
    assert ooo is False
    assert manager.state_store.get_state("TRK-07").worst_health_index == 0.85

    ok2 = manager.ingest_prediction(
        source_asset_id="TRK-07-MTR",
        health_index=0.80,
        defect_stage="Incipient Pitting",
        timestamp=t2,
        sequence_num=11
    )
    assert ok2 is True
    assert manager.state_store.get_state("TRK-07").worst_health_index == 0.80


def test_07_pm_constraints_do_not_override_mandatory_ro_availability(manager, now_utc):
    """Scenario 7: PM-derived constraints do not override mandatory RO availability constraints."""
    manager.ingest_prediction(
        source_asset_id="SH001-HOIST",
        health_index=1.0,
        p_risk=0.01,
        defect_stage="Healthy",
        timestamp=now_utc,
        sequence_num=1
    )
    eff_avail = manager.get_shovel_availability("SH001", mandatory_ro_availability=0.0)
    assert eff_avail == 0.0

    manager.ingest_prediction(
        source_asset_id="SH002-HOIST",
        health_index=0.15,
        p_risk=0.95,
        defect_stage="Severe Spalling",
        timestamp=now_utc,
        sequence_num=1
    )
    eff_avail_safety = manager.get_shovel_availability("SH002", mandatory_ro_availability=1.0)
    assert eff_avail_safety == 0.0

    manager.ingest_prediction(
        source_asset_id="SH003-HYD",
        health_index=0.85,
        p_risk=0.20,
        defect_stage="Incipient Pitting",
        timestamp=now_utc,
        sequence_num=1
    )
    eff_partial = manager.get_shovel_availability("SH003", mandatory_ro_availability=0.80)
    assert eff_partial == 0.80


def test_08_original_ro_behavior_unchanged_when_disabled(manager, now_utc):
    """Scenario 8: The original RO behavior remains unchanged when integration is disabled."""
    manager.ingest_prediction(
        source_asset_id="TRK-08-MTR",
        health_index=0.10,
        p_risk=0.99,
        defect_stage="Severe Spalling",
        timestamp=now_utc,
        sequence_num=1
    )
    manager.ingest_prediction(
        source_asset_id="SH001-HOIST",
        health_index=0.10,
        p_risk=0.99,
        defect_stage="Severe Spalling",
        timestamp=now_utc,
        sequence_num=1
    )

    assert manager.get_truck_constraint("TRK-08").is_grounded is True
    assert manager.get_shovel_availability("SH001", mandatory_ro_availability=1.0) == 0.0

    manager.disable()
    assert manager.is_enabled() is False

    c_disabled = manager.get_truck_constraint("TRK-08")
    assert c_disabled.effective_payload_tons == 360.0
    assert c_disabled.is_grounded is False
    assert c_disabled.payload_derate_pct == 0.0

    shv_disabled = manager.get_shovel_availability("SH001", mandatory_ro_availability=0.75)
    assert shv_disabled == 0.75

    manager.enable()
    assert manager.get_truck_constraint("TRK-08").is_grounded is True
    assert manager.get_shovel_availability("SH001", mandatory_ro_availability=1.0) == 0.0


def test_09_integrated_simulation_reproducibility_with_fixed_seeds(now_utc):
    """Scenario 9: Integrated simulation results are reproducible with fixed seeds."""
    def run_sim_experiment(seed: int) -> list:
        mgr = PMROIntegrationManager(enabled=True)
        rng = random.Random(seed)
        decisions = []
        for i in range(1, 6):
            tid = f"TRK-{i:02d}"
            hi = round(rng.uniform(0.35, 1.0), 2)
            stage = "Severe Spalling" if hi < 0.40 else ("Moderate Pitting" if hi < 0.70 else ("Incipient Pitting" if hi < 0.90 else "Healthy"))
            mgr.ingest_prediction(
                source_asset_id=f"{tid}-MTR",
                health_index=hi,
                defect_stage=stage,
                timestamp=now_utc,
                sequence_num=1
            )
            c = mgr.get_truck_constraint(tid)
            decisions.append((tid, c.effective_payload_tons, c.is_grounded, c.route_status))
        return decisions

    run_a = run_sim_experiment(seed=42)
    run_b = run_sim_experiment(seed=42)
    run_c = run_sim_experiment(seed=99)

    assert run_a == run_b
    assert run_a != run_c


def test_10_decision_logs_traceability_and_auditability(manager, now_utc):
    """Scenario 10: Decision logs contain complete information explaining assignment or restriction."""
    manager.clear()
    manager.ingest_prediction(
        source_asset_id="TRK-09-MTR",
        health_index=0.62,
        defect_stage="Moderate Pitting",
        confidence=0.91,
        timestamp=now_utc,
        sequence_num=1
    )

    _ = manager.get_truck_constraint("TRK-09")
    _ = manager.get_shovel_availability("SH002", mandatory_ro_availability=0.95)

    logs = manager.get_decision_logs()
    assert len(logs) >= 2

    truck_log = next(l for l in logs if l["equipment_id"] == "TRK-09")
    assert truck_log["category"] == "HAUL_TRUCK"
    assert truck_log["defect_stage"] == "Moderate Pitting"
    assert truck_log["applied_constraint"]["derate_pct"] == 20.0
    assert truck_log["decision_action"] == "RESTRICTED_FLAT_HAUL"
    assert len(truck_log["reason"]) > 10
    assert truck_log["integration_enabled"] is True
    assert "log_id" in truck_log
    assert "timestamp" in truck_log
