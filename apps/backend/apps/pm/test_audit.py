from django.test import SimpleTestCase
from unittest.mock import patch
from .telemetry_pipeline import TelemetryPipeline
from .services import classify_rock_drill_cycle, CANONICAL_54_FEATURES
from .vibration_service import VibrationCBMInferenceEngine


class AuditChecks(SimpleTestCase):
    def test_missing_model(self):
        with patch("apps.pm.services.get_lightgbm_model", return_value=None):
            with self.assertRaises(RuntimeError):
                classify_rock_drill_cycle(dict.fromkeys(CANONICAL_54_FEATURES, 1))

    def test_waveform_contract(self):
        pipeline = TelemetryPipeline()
        ch = list(range(128))
        raw = dict(pin=ch, pdmp=ch, po=ch)
        data = dict(machine_id="ROCK_DRILL", timestamp="2026-01-01T00:00:00Z")
        for bad in [dict(pin=ch), dict(raw, po=ch[:-1]), dict(raw, po=[float("nan")]*128)]:
            self.assertFalse(pipeline.validate_telemetry(dict(data, raw_waveforms=bad, sample_rate_hz=50000))[0])
        data.update(raw_waveforms=raw)
        # Missing or wrong sample_rate_hz must be rejected (no silent 50 kHz inference)
        self.assertFalse(pipeline.validate_telemetry(data)[0])
        self.assertFalse(pipeline.validate_telemetry(dict(data, sample_rate_hz=100))[0])
        self.assertFalse(pipeline.validate_telemetry(dict(data, sample_rate_hz=True))[0])
        valid_data = dict(data, sample_rate_hz=50000)
        # Validation alone must not mutate timestamp state
        self.assertTrue(pipeline.validate_telemetry(valid_data)[0])
        self.assertTrue(pipeline.validate_telemetry(valid_data)[0])
        # Processing commits timestamp atomically on success and rejects duplicates
        self.assertEqual(pipeline.process_telemetry(valid_data, persist_db=False)["status"], "SUCCESS")
        self.assertEqual(pipeline.process_telemetry(valid_data, persist_db=False)["status"], "REJECTED")

    def test_motor_schema(self):
        with patch("apps.pm.vibration_service.lgb.Booster") as loader:
            loader.return_value.num_feature.return_value = 71
            names = VibrationCBMInferenceEngine().feature_names
            self.assertEqual(len(names), 71)
            self.assertNotIn("load_N", names)

    def test_stream_isolation_and_persistence(self):
        pipeline = TelemetryPipeline()
        sensors = dict(Torque=72.5, Vibration=.62, Bearing_Temp_SolidEnd=66.4, Bearing_Temp_LiquidEnd=60.8)
        for machine in ["CFG42_A", "CFG42_B"]:
            data = dict(machine_id=machine, timestamp="2026-01-01T00:00:00Z", sensors=sensors)
            inf = pipeline.process_telemetry(data, persist_db=False)["inference"]
            self.assertEqual(inf["step_index"], 1)
            self.assertGreater(inf["persistence_cds_15m"], 0)
            self.assertEqual(inf["persistence_cds_15m"], inf["composite_anomaly_score"])

    def test_unknown_machine_is_unassessed(self):
        data = dict(machine_id="BENCH", timestamp="2026-01-01T00:00:00Z", sensors={"ax_g":1})
        result = TelemetryPipeline().process_telemetry(data, persist_db=False)
        self.assertEqual(result["inference"]["operational_status"], "UNASSESSED")

    def test_bench_post(self):
        data = dict(machine_id="BENCH_01", timestamp="2026-01-02T00:00:01Z", is_simulated=False,
                    persist_db=False, sensors=dict(uptime_ms=1000, ax_g=0, ay_g=0, az_g=1, ambient_c=25))
        response = self.client.post("/api/telemetry/ingest/", data, content_type="application/json")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["inference"]["operational_status"], "UNASSESSED")

    def test_missing_artifacts_and_explanation(self):
        from apps.pm import services
        with patch.object(services, "_CACHED_LIGHTGBM_MODEL", None), patch("pathlib.Path.exists",return_value=False):
            self.assertIsNone(services.get_lightgbm_model())
        with patch.object(services, "get_tree_explainer", return_value=None):
            result = services.classify_rock_drill_cycle(services.get_preset_test_cycles()[0]["features"])
            self.assertEqual(result["top_xai"], [])
            self.assertEqual(result["xai_method"], "unavailable")

    def test_competing_same_stream_concurrency(self):
        import threading
        pipeline = TelemetryPipeline()
        sensors = dict(Torque=72.5, Vibration=0.62, Bearing_Temp_SolidEnd=66.4, Bearing_Temp_LiquidEnd=60.8)
        payload = dict(machine_id="CFG42_RACE", timestamp="2026-01-01T00:00:00Z", sensors=sensors)
        n_threads = 10
        barrier = threading.Barrier(n_threads)
        statuses = []
        lock = threading.Lock()

        def submit():
            barrier.wait(timeout=5)
            res = pipeline.process_telemetry(payload, persist_db=False)
            with lock:
                statuses.append(res["status"])

        threads = [threading.Thread(target=submit) for _ in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)

        self.assertEqual(len(statuses), n_threads)
        self.assertEqual(statuses.count("SUCCESS"), 1)
        self.assertEqual(statuses.count("REJECTED"), n_threads - 1)
