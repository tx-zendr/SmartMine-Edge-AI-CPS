"""
Integration Test Suite for PM-to-RO CPS Integration Layer.
===========================================================
Specification: SPEC-CPS-PMRO-001 (docs/specifications/PM_TO_RO_INTEGRATION_SPECIFICATION.md)
Module: apps.resource_opt.test_pm_ro_integration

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
from datetime import datetime, timezone, timedelta
from django.test import TestCase

from apps.resource_opt.pm_integration import (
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


class PMROIntegrationTestCase(TestCase):
    """Rigorous verification of the 10 CPS integration requirements."""

    def setUp(self):
        # Fresh isolated manager instance per test
        self.manager = PMROIntegrationManager(
            enabled=True,
            unknown_policy=UnknownEquipmentPolicy.SAFE_FALLBACK,
            missing_policy=MissingDataPolicy.NEUTRAL_DEFAULT,
            max_staleness_seconds=1800.0  # 30 min
        )
        self.now = datetime.now(timezone.utc)

    def test_01_healthy_equipment_remains_eligible(self):
        """Scenario 1: Healthy equipment remains eligible under existing RO rules."""
        # Ingest nominal healthy telemetry for TRK-01 and SH001
        res_trk = self.manager.ingest_prediction(
            source_asset_id="TRK-01-MTR",
            health_index=0.98,
            p_risk=0.04,
            severity_score=0.2,
            defect_stage="Healthy",
            iso_zone="Zone A",
            action_tier="TIER-1: NORMAL RUN",
            confidence=0.99,
            timestamp=self.now,
            sequence_num=1
        )
        self.assertTrue(res_trk)

        res_shv = self.manager.ingest_prediction(
            source_asset_id="SH001-HOIST",
            health_index=0.95,
            p_risk=0.06,
            severity_score=0.4,
            defect_stage="Healthy",
            iso_zone="Zone A",
            confidence=0.97,
            timestamp=self.now,
            sequence_num=1
        )
        self.assertTrue(res_shv)

        # Check Truck Constraints
        trk_c = self.manager.get_truck_constraint("TRK-01")
        self.assertEqual(trk_c.payload_derate_pct, 0.0)
        self.assertEqual(trk_c.effective_payload_tons, 360.0)
        self.assertEqual(trk_c.speed_factor, 1.0)
        self.assertEqual(trk_c.max_elevation_allowed_m, 250.0)
        self.assertFalse(trk_c.is_grounded)
        self.assertEqual(trk_c.route_status, "PERMITTED_ALL_ROUTES")

        # Check Shovel Availability
        shv_avail = self.manager.get_shovel_availability("SH001", mandatory_ro_availability=1.0)
        self.assertEqual(shv_avail, 1.0)

        # Route evaluation: Permit full steep ramp haul
        eval_res = self.manager.evaluate_route_dispatch("TRK-01", "SH001", bench_elevation_m=120.0)
        self.assertTrue(eval_res["permitted"])
        self.assertEqual(eval_res["status"], "APPROVED")

    def test_02_maintenance_flagged_equipment_restricted(self):
        """Scenario 2: Equipment flagged for maintenance receives configured restrictions."""
        # 1. Incipient Pitting (Zone B) -> 10% derate, <=80m elevation lift
        self.manager.ingest_prediction(
            source_asset_id="TRK-02-MTR",
            health_index=0.82,
            p_risk=0.25,
            severity_score=2.1,
            defect_stage="Incipient Pitting",
            iso_zone="Zone B",
            confidence=0.92,
            timestamp=self.now,
            sequence_num=1
        )
        c_b = self.manager.get_truck_constraint("TRK-02")
        self.assertEqual(c_b.payload_derate_pct, 10.0)
        self.assertEqual(c_b.effective_payload_tons, 324.0)  # 360 * 0.90
        self.assertEqual(c_b.max_elevation_allowed_m, 80.0)
        self.assertFalse(c_b.is_grounded)
        self.assertEqual(c_b.route_status, "PERMITTED_DERATED")

        # Steep ramp dispatch rejected (>80m), shallow ramp approved (45m)
        steep_eval = self.manager.evaluate_route_dispatch("TRK-02", "SH001", bench_elevation_m=110.0)
        self.assertFalse(steep_eval["permitted"])
        self.assertEqual(steep_eval["status"], "PROHIBITED_RAMP_GRADIENT_EXCEEDED")

        shallow_eval = self.manager.evaluate_route_dispatch("TRK-02", "SH001", bench_elevation_m=45.0)
        self.assertTrue(shallow_eval["permitted"])

        # 2. Moderate Pitting (Zone C) -> 20% derate, <=50m elevation lift
        self.manager.ingest_prediction(
            source_asset_id="TRK-03-MTR",  # CAT 797F (363t)
            health_index=0.55,
            p_risk=0.55,
            severity_score=4.8,
            defect_stage="Moderate Pitting",
            iso_zone="Zone C",
            confidence=0.88,
            timestamp=self.now,
            sequence_num=1
        )
        c_c = self.manager.get_truck_constraint("TRK-03")
        self.assertEqual(c_c.payload_derate_pct, 20.0)
        self.assertAlmostEqual(c_c.effective_payload_tons, 290.4, places=1)  # 363 * 0.80
        self.assertEqual(c_c.max_elevation_allowed_m, 50.0)
        self.assertEqual(c_c.speed_factor, 0.85)

        # 3. Shovel Moderate Pitting -> Service availability derate to 0.65
        self.manager.ingest_prediction(
            source_asset_id="SH002-HOIST",
            health_index=0.52,
            p_risk=0.58,
            severity_score=4.9,
            defect_stage="Moderate Pitting",
            iso_zone="Zone C",
            timestamp=self.now,
            sequence_num=1
        )
        shv_avail_c = self.manager.get_shovel_availability("SH002", mandatory_ro_availability=1.0)
        self.assertEqual(shv_avail_c, 0.65)

    def test_03_high_risk_equipment_grounded(self):
        """Scenario 3: High-risk equipment is handled according to approved grounding policy."""
        # Severe Spalling on TRK-04
        self.manager.ingest_prediction(
            source_asset_id="TRK-04-MTR",
            health_index=0.22,
            p_risk=0.92,
            severity_score=8.5,
            defect_stage="Severe Spalling",
            iso_zone="Zone D",
            action_tier="TIER-4: IMMEDIATE INTERVENTION",
            confidence=0.96,
            timestamp=self.now,
            sequence_num=1
        )
        c_grounded = self.manager.get_truck_constraint("TRK-04")
        self.assertEqual(c_grounded.payload_derate_pct, 100.0)
        self.assertEqual(c_grounded.effective_payload_tons, 0.0)
        self.assertEqual(c_grounded.speed_factor, 0.0)
        self.assertTrue(c_grounded.is_grounded)
        self.assertEqual(c_grounded.route_status, "GROUNDED_EMERGENCY_OVERHAUL")

        # Route evaluation must divert to maintenance bay
        eval_grounded = self.manager.evaluate_route_dispatch("TRK-04", "SH001", bench_elevation_m=20.0)
        self.assertFalse(eval_grounded["permitted"])
        self.assertEqual(eval_grounded["status"], "PROHIBITED_GROUNDED")
        self.assertEqual(eval_grounded["recommended_action"], "DIVERT_TO_MAINTENANCE_BAY")

        # Shovel severe fault -> Availability grounded to 0.0
        self.manager.ingest_prediction(
            source_asset_id="SH003-HYD",
            health_index=0.18,
            p_risk=0.95,
            severity_score=9.1,
            defect_stage="Severe Spalling",
            timestamp=self.now,
            sequence_num=1
        )
        shv_grounded = self.manager.get_shovel_availability("SH003", mandatory_ro_availability=1.0)
        self.assertEqual(shv_grounded, 0.0)

    def test_04_unknown_equipment_identifiers_handled(self):
        """Scenario 4: Unknown equipment identifiers are rejected or safely handled."""
        # 1. Under REJECT policy -> raises UnknownEquipmentError
        strict_manager = PMROIntegrationManager(unknown_policy=UnknownEquipmentPolicy.REJECT)
        with self.assertRaises(UnknownEquipmentError):
            strict_manager.ingest_prediction(
                source_asset_id="UNKNOWN_PHANTOM_RIG_99",
                health_index=0.50
            )

        # 2. Under SAFE_FALLBACK policy -> returns False, leaves fleet state clean
        res = self.manager.ingest_prediction(
            source_asset_id="UNKNOWN_HAULER_404",
            health_index=0.30
        )
        self.assertFalse(res)

    def test_05_missing_stale_invalid_predictions_handled(self):
        """Scenario 5: Missing, stale, invalid, and unavailable PM predictions handled explicitly."""
        # 1. Missing data: Unmonitored truck must be explicitly labeled UNMONITORED
        state_unmon = self.manager.state_store.get_state("TRK-18")
        self.assertEqual(state_unmon.state_status, "UNMONITORED")
        self.assertEqual(state_unmon.mean_confidence, 0.50)

        # 2. Stale data: Ingestion timestamp 45 minutes in the past (> 30 min limit)
        stale_time = self.now - timedelta(minutes=45)
        self.manager.ingest_prediction(
            source_asset_id="TRK-05-MTR",
            health_index=0.98,
            defect_stage="Healthy",
            timestamp=stale_time,
            sequence_num=1
        )
        # Check that state detects staleness and enforces conservative derate
        state_stale = self.manager.state_store.get_state("TRK-05", reference_time=self.now)
        self.assertTrue(state_stale.is_stale)
        c_stale = self.manager.get_truck_constraint("TRK-05", reference_time=self.now)
        self.assertEqual(c_stale.payload_derate_pct, 10.0)  # Conservative buffer applied
        self.assertIn("staleness", c_stale.decision_reason.lower())

        # 3. Invalid data: NaN or Inf raises InvalidTelemetryError
        with self.assertRaises(InvalidTelemetryError):
            PMPredictionPayload(
                source_asset_id="TRK-06-MTR",
                health_index=float("nan")
            )

    def test_06_duplicate_and_out_of_order_protection(self):
        """Scenario 6: Duplicate or out-of-order predictions do not corrupt equipment state."""
        t1 = self.now
        t2 = self.now + timedelta(seconds=10)
        t_replayed = self.now - timedelta(seconds=30)

        # First packet: seq=10 at t1
        ok1 = self.manager.ingest_prediction(
            source_asset_id="TRK-07-MTR",
            health_index=0.85,
            defect_stage="Incipient Pitting",
            timestamp=t1,
            sequence_num=10
        )
        self.assertTrue(ok1)
        self.assertEqual(self.manager.state_store.get_state("TRK-07").worst_health_index, 0.85)

        # Duplicate packet: seq=10 at t1 -> Discarded
        dup = self.manager.ingest_prediction(
            source_asset_id="TRK-07-MTR",
            health_index=0.50,  # False corrupted value
            timestamp=t1,
            sequence_num=10
        )
        self.assertFalse(dup)
        self.assertEqual(self.manager.state_store.get_state("TRK-07").worst_health_index, 0.85)

        # Out-of-order packet: seq=8 at t_replayed -> Discarded
        ooo = self.manager.ingest_prediction(
            source_asset_id="TRK-07-MTR",
            health_index=0.20,  # Replayed old crash
            timestamp=t_replayed,
            sequence_num=8
        )
        self.assertFalse(ooo)
        self.assertEqual(self.manager.state_store.get_state("TRK-07").worst_health_index, 0.85)

        # Valid newer packet: seq=11 at t2 -> Accepted
        ok2 = self.manager.ingest_prediction(
            source_asset_id="TRK-07-MTR",
            health_index=0.80,
            defect_stage="Incipient Pitting",
            timestamp=t2,
            sequence_num=11
        )
        self.assertTrue(ok2)
        self.assertEqual(self.manager.state_store.get_state("TRK-07").worst_health_index, 0.80)

    def test_07_pm_constraints_do_not_override_mandatory_ro_availability(self):
        """Scenario 7: PM-derived constraints do not override mandatory RO availability constraints."""
        # Shovel SH001 is scheduled for 0% availability by RO (e.g. bench blasting or changeover)
        # Even if PM diagnostic reports 100% Healthy (HI=1.0), effective availability must remain 0.0!
        self.manager.ingest_prediction(
            source_asset_id="SH001-HOIST",
            health_index=1.0,
            p_risk=0.01,
            defect_stage="Healthy",
            timestamp=self.now,
            sequence_num=1
        )
        eff_avail = self.manager.get_shovel_availability("SH001", mandatory_ro_availability=0.0)
        self.assertEqual(eff_avail, 0.0)  # min(0.0, 1.0) = 0.0

        # Conversely, if RO says 1.0, but PM says Grounded (0.0), safety rule triggers
        self.manager.ingest_prediction(
            source_asset_id="SH002-HOIST",
            health_index=0.15,
            p_risk=0.95,
            defect_stage="Severe Spalling",
            timestamp=self.now,
            sequence_num=1
        )
        eff_avail_safety = self.manager.get_shovel_availability("SH002", mandatory_ro_availability=1.0)
        self.assertEqual(eff_avail_safety, 0.0)  # min(1.0, 0.0) = 0.0

        # Partial RO availability: RO says 0.80, PM says 0.90 -> min(0.80, 0.90) = 0.80
        self.manager.ingest_prediction(
            source_asset_id="SH003-HYD",
            health_index=0.85,
            p_risk=0.20,
            defect_stage="Incipient Pitting",
            timestamp=self.now,
            sequence_num=1
        )
        eff_partial = self.manager.get_shovel_availability("SH003", mandatory_ro_availability=0.80)
        self.assertEqual(eff_partial, 0.80)

    def test_08_original_ro_behavior_unchanged_when_disabled(self):
        """Scenario 8: The original RO behavior remains unchanged when integration is disabled."""
        # Ingest severe degradation for TRK-08 and SH001
        self.manager.ingest_prediction(
            source_asset_id="TRK-08-MTR",
            health_index=0.10,
            p_risk=0.99,
            defect_stage="Severe Spalling",
            timestamp=self.now,
            sequence_num=1
        )
        self.manager.ingest_prediction(
            source_asset_id="SH001-HOIST",
            health_index=0.10,
            p_risk=0.99,
            defect_stage="Severe Spalling",
            timestamp=self.now,
            sequence_num=1
        )

        # 1. When enabled -> Truck grounded (0t), shovel grounded (0.0)
        self.assertTrue(self.manager.get_truck_constraint("TRK-08").is_grounded)
        self.assertEqual(self.manager.get_shovel_availability("SH001", mandatory_ro_availability=1.0), 0.0)

        # 2. Disable integration
        self.manager.disable()
        self.assertFalse(self.manager.is_enabled())

        # When disabled -> Truck returns nominal 360t, ungrounded; Shovel returns exact input 1.0
        c_disabled = self.manager.get_truck_constraint("TRK-08")
        self.assertEqual(c_disabled.effective_payload_tons, 360.0)
        self.assertFalse(c_disabled.is_grounded)
        self.assertEqual(c_disabled.payload_derate_pct, 0.0)

        shv_disabled = self.manager.get_shovel_availability("SH001", mandatory_ro_availability=0.75)
        self.assertEqual(shv_disabled, 0.75)

        # 3. Re-enable -> Health constraints immediately resume
        self.manager.enable()
        self.assertTrue(self.manager.get_truck_constraint("TRK-08").is_grounded)
        self.assertEqual(self.manager.get_shovel_availability("SH001", mandatory_ro_availability=1.0), 0.0)

    def test_09_integrated_simulation_reproducibility_with_fixed_seeds(self):
        """Scenario 9: Integrated simulation results are reproducible with fixed seeds."""
        def run_sim_experiment(seed: int) -> list:
            mgr = PMROIntegrationManager(enabled=True)
            rng = random.Random(seed)
            # Seed 5 trucks with randomized wear states
            decisions = []
            for i in range(1, 6):
                tid = f"TRK-{i:02d}"
                hi = round(rng.uniform(0.35, 1.0), 2)
                stage = "Severe Spalling" if hi < 0.40 else ("Moderate Pitting" if hi < 0.70 else ("Incipient Pitting" if hi < 0.90 else "Healthy"))
                mgr.ingest_prediction(
                    source_asset_id=f"{tid}-MTR",
                    health_index=hi,
                    defect_stage=stage,
                    timestamp=self.now,
                    sequence_num=1
                )
                c = mgr.get_truck_constraint(tid)
                decisions.append((tid, c.effective_payload_tons, c.is_grounded, c.route_status))
            return decisions

        run_a = run_sim_experiment(seed=42)
        run_b = run_sim_experiment(seed=42)
        run_c = run_sim_experiment(seed=99)

        # Exact match between run_a and run_b with identical seed
        self.assertEqual(run_a, run_b)
        # Run_c with different seed produces different decisions
        self.assertNotEqual(run_a, run_c)

    def test_10_decision_logs_traceability_and_auditability(self):
        """Scenario 10: Decision logs contain complete information explaining assignment or restriction."""
        self.manager.clear()
        self.manager.ingest_prediction(
            source_asset_id="TRK-09-MTR",
            health_index=0.62,
            defect_stage="Moderate Pitting",
            confidence=0.91,
            timestamp=self.now,
            sequence_num=1
        )

        # Trigger decision evaluations
        _ = self.manager.get_truck_constraint("TRK-09")
        _ = self.manager.get_shovel_availability("SH002", mandatory_ro_availability=0.95)

        logs = self.manager.get_decision_logs()
        self.assertGreaterEqual(len(logs), 2)

        truck_log = next(l for l in logs if l["equipment_id"] == "TRK-09")
        self.assertEqual(truck_log["category"], "HAUL_TRUCK")
        self.assertEqual(truck_log["defect_stage"], "Moderate Pitting")
        self.assertEqual(truck_log["applied_constraint"]["derate_pct"], 20.0)
        self.assertEqual(truck_log["decision_action"], "RESTRICTED_FLAT_HAUL")
        self.assertTrue(len(truck_log["reason"]) > 10)
        self.assertTrue(truck_log["integration_enabled"])
        self.assertIn("log_id", truck_log)
        self.assertIn("timestamp", truck_log)
