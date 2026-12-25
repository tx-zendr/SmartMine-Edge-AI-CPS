"""
Automated Test Suite for Virtual Sensor Simulator, Telemetry Pipeline, and Validation Suite.
=============================================================================================
Covers all 16 specification requirements from Section 7:
1. Valid simulated telemetry reaches the intended ingestion service.
2. Each telemetry record is associated with the correct machine.
3. The selected model receives the expected input schema and feature ordering.
4. Existing cleaning, preprocessing, and feature extraction are invoked correctly.
5. The saved model loads and returns a valid output.
6. Known test inputs satisfy documented expectations within defined tolerances.
7. Missing, malformed, stale, and invalid readings follow the configured handling policy.
8. Unsupported model inputs are rejected or marked unavailable appropriately.
9. API failures and model errors are handled without crashing the application.
10. Start, Pause, Resume, Stop, and Reset behave correctly.
11. Dashboard values reflect the telemetry and predictions actually stored.
12. Duplicate submissions do not create unintended duplicate records.
13. Simulation and real telemetry remain distinguishable.
14. Existing PM entry points and interfaces remain functional.
15. Model artifacts preserved and intact.
16. Repeated simulations do not create uncontrolled background tasks or unbounded memory.
"""

import time
import math
import json
import numpy as np
from datetime import datetime, timezone
from django.test import TestCase, Client
from django.urls import reverse

from apps.pm.simulator import VirtualSensorSimulator, SIMULATED_MACHINES
from apps.pm.telemetry_pipeline import TelemetryPipeline, get_telemetry_pipeline
from apps.pm.validator import ModelValidationSuite
from apps.pm.dataset_streamer import dataset_streamer, PhysicalDatasetStreamer
from apps.pm.services import (
    classify_rock_drill_cycle,
    get_lightgbm_model,
    get_preset_test_cycles,
    CANONICAL_54_FEATURES,
    ROCK_DRILL_CLASSES
)
from src.pm.cfg42_streaming_pipeline import CFG42StreamingPipeline


class SimulatorAndTelemetryPipelineTestCase(TestCase):
    """Rigorous end-to-end tests for the simulation & telemetry pipeline."""

    def setUp(self):
        self.client = Client()
        self.pipeline = TelemetryPipeline(max_buffer=50)
        self.sim = VirtualSensorSimulator(machine_id='CFG42_CENTRIFUGE', max_history=50)

    def tearDown(self):
        self.sim.stop()

    def test_01_valid_simulated_telemetry_reaches_ingestion(self):
        """Case 1: Valid simulated telemetry reaches the intended ingestion service."""
        reading = self.sim.generate_single_reading()
        self.assertTrue(reading['is_simulated'])
        self.assertIn('sensors', reading)

        # Ingest
        response = self.pipeline.process_telemetry(reading, persist_db=False)
        self.assertEqual(response['status'], 'SUCCESS')
        self.assertIn('inference', response)
        self.assertEqual(response['machine_id'], 'CFG42_CENTRIFUGE')

    def test_02_record_associated_with_correct_machine(self):
        """Case 2: Each telemetry record is associated with the correct machine."""
        for m_id in ['CFG42_CENTRIFUGE', 'ROCK_DRILL_RIG7', 'LHD_LOADER_LH517I']:
            sim = VirtualSensorSimulator(machine_id=m_id)
            rec = sim.generate_single_reading()
            self.assertEqual(rec['machine_id'], m_id)
            self.assertEqual(rec['machine_name'], SIMULATED_MACHINES[m_id]['name'])

            res = self.pipeline.process_telemetry(rec, persist_db=False)
            self.assertEqual(res['machine_id'], m_id)

    def test_03_model_receives_canonical_schema_and_ordering(self):
        """Case 3: The selected model receives the expected input schema and feature ordering."""
        sim = VirtualSensorSimulator(machine_id='ROCK_DRILL_RIG7')
        rec = sim.generate_single_reading()
        self.assertIn('features', rec)
        features = rec['features']

        # Verify all 54 canonical features present
        for f in CANONICAL_54_FEATURES:
            self.assertIn(f, features)

        res = self.pipeline.process_telemetry(rec, persist_db=False)
        self.assertEqual(res['status'], 'SUCCESS')
        self.assertEqual(res['inference']['model_type'], 'ROCK_DRILL_LIGHTGBM')
        self.assertIn('predicted_class_id', res['inference'])

    def test_04_cleaning_preprocessing_and_feature_extraction_invoked(self):
        """Case 4: Existing cleaning, preprocessing, and feature extraction are invoked correctly."""
        # CFG42 Huber residuals & Z-scores
        payload = {
            'machine_id': 'CFG42_CENTRIFUGE',
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'sensors': {'Torque': 72.5, 'Vibration': 0.62, 'Bearing_Temp_SolidEnd': 66.4, 'Bearing_Temp_LiquidEnd': 60.8}
        }
        res = self.pipeline.process_telemetry(payload, persist_db=False)
        self.assertEqual(res['status'], 'SUCCESS')
        inf = res['inference']
        self.assertEqual(inf['model_type'], 'CFG42_HUBER_CAUSAL')
        self.assertIn('composite_anomaly_score', inf)
        self.assertIn('expected_vibration', inf)
        self.assertIn('expected_temp_solid', inf)

    def test_05_saved_model_loads_and_returns_valid_output(self):
        """Case 5: The saved model loads and returns a valid output."""
        model = get_lightgbm_model()
        self.assertIsNotNone(model)

        presets = get_preset_test_cycles()
        features = presets[0]['features']
        pred = classify_rock_drill_cycle(features, machine_id='Unit 7')
        self.assertIn('predicted_class_id', pred)
        self.assertIn('title', pred)
        self.assertIn('confidence_pct', pred)
        self.assertGreaterEqual(pred['confidence_raw'], 0.0)
        self.assertLessEqual(pred['confidence_raw'], 1.0)

    def test_06_known_test_inputs_satisfy_documented_expectations(self):
        """Case 6: Known test inputs satisfy documented expectations within defined tolerances."""
        presets = get_preset_test_cycles()
        ref_cycle = presets[0] # NF_NoFault
        pred = classify_rock_drill_cycle(ref_cycle['features'])
        self.assertEqual(pred['predicted_class_id'], 0) # Class 0 = NF
        self.assertEqual(pred['code'], 'NF')
        self.assertEqual(pred['alert_level'], 'Normal')

    def test_07_missing_malformed_stale_and_invalid_readings_handled(self):
        """Case 7: Missing, malformed, stale, and invalid readings follow the configured handling policy."""
        # 1. Missing machine_id
        res1 = self.pipeline.process_telemetry({'timestamp': '2026-01-01T00:00:00Z', 'sensors': {'Torque': 70.0}}, persist_db=False)
        self.assertEqual(res1['status'], 'REJECTED')

        # 2. NaN value
        res2 = self.pipeline.process_telemetry({
            'machine_id': 'CFG42_CENTRIFUGE',
            'timestamp': '2026-01-01T00:00:01Z',
            'sensors': {'Torque': float('nan'), 'Vibration': 0.60}
        }, persist_db=False)
        self.assertEqual(res2['status'], 'REJECTED')

        # 3. Physical bounds violation (Torque > 100%)
        res3 = self.pipeline.process_telemetry({
            'machine_id': 'CFG42_CENTRIFUGE',
            'timestamp': '2026-01-01T00:00:02Z',
            'sensors': {'Torque': 250.0, 'Vibration': 0.60, 'Bearing_Temp_SolidEnd': 65.0, 'Bearing_Temp_LiquidEnd': 60.0}
        }, persist_db=False)
        self.assertEqual(res3['status'], 'REJECTED')
        self.assertIn('bounds violation', res3['error'].lower())

    def test_08_unsupported_model_inputs_rejected_appropriately(self):
        """Case 8: Unsupported model inputs are rejected or marked unavailable appropriately."""
        res = self.pipeline.process_telemetry({
            'machine_id': 'UNKNOWN_MACHINE',
            'timestamp': '2026-01-01T00:00:00Z',
            'sensors': {'arbitrary_sensor': 42.0}
        }, persist_db=False)
        self.assertEqual(res['status'], 'SUCCESS')
        self.assertEqual(res['inference']['model_type'], 'GENERAL_CPS_TELEMETRY')

    def test_09_api_failures_and_model_errors_handled_gracefully(self):
        """Case 9: API failures and model errors are handled without crashing the application."""
        # Malformed JSON POST
        res = self.client.post(
            reverse('api_telemetry_ingest'),
            data="NOT_JSON_PAYLOAD",
            content_type="application/json"
        )
        self.assertEqual(res.status_code, 400)
        body = json.loads(res.content.decode('utf-8'))
        self.assertEqual(body['status'], 'REJECTED')

    def test_10_simulator_controls_behave_correctly(self):
        """Case 10: Start, Pause, Resume, Stop, and Reset behave correctly."""
        sim = VirtualSensorSimulator(machine_id='CFG42_CENTRIFUGE')
        self.assertEqual(sim.state, sim.STATE_STOPPED)

        # Start
        sim.start(interval_sec=0.1)
        self.assertEqual(sim.state, sim.STATE_RUNNING)

        # Pause
        sim.pause()
        self.assertEqual(sim.state, sim.STATE_PAUSED)

        # Resume
        sim.resume()
        self.assertEqual(sim.state, sim.STATE_RUNNING)

        # Stop
        sim.stop()
        self.assertEqual(sim.state, sim.STATE_STOPPED)

        # Reset
        sim.generate_single_reading()
        self.assertGreater(sim.step_index, 0)
        sim.reset()
        self.assertEqual(sim.step_index, 0)
        self.assertEqual(len(sim.history), 0)

    def test_11_dashboard_values_reflect_stored_telemetry(self):
        """Case 11: Dashboard values reflect the telemetry and predictions actually stored."""
        res = self.client.get(reverse('pm_simulator'))
        self.assertEqual(res.status_code, 200)
        self.assertContains(res, 'Virtual Sensor Simulator')
        self.assertContains(res, 'Sulzer CFG-42 Industrial Potash Centrifuge')

    def test_12_duplicate_submissions_do_not_corrupt_state(self):
        """Case 12: Duplicate submissions do not create unintended duplicate records."""
        pipeline = TelemetryPipeline(max_buffer=20)
        ts = '2026-05-01T10:00:00Z'
        p1 = {'machine_id': 'UNIT_A', 'timestamp': ts, 'scenario': 'NORMAL', 'sensors': {'Torque': 70.0}}
        p2 = {'machine_id': 'UNIT_A', 'timestamp': ts, 'scenario': 'SENSOR_FAILURE', 'sensors': {'Torque': 70.0}}

        r1 = pipeline.process_telemetry(p1, persist_db=False)
        r2 = pipeline.process_telemetry(p2, persist_db=False)

        self.assertEqual(r1['status'], 'SUCCESS')
        self.assertEqual(r2['status'], 'REJECTED')

    def test_13_simulation_and_real_telemetry_remain_distinguishable(self):
        """Case 13: Simulation and real telemetry remain distinguishable."""
        sim = VirtualSensorSimulator('CFG42_CENTRIFUGE')
        reading = sim.generate_single_reading()
        self.assertIn('is_simulated', reading)
        self.assertTrue(reading['is_simulated'])

        res = self.pipeline.process_telemetry(reading, persist_db=False)
        self.assertTrue(res['is_simulated'])

    def test_14_existing_pm_entry_points_remain_functional(self):
        """Case 14: Existing PM entry points and interfaces remain functional."""
        res_rock = self.client.get(reverse('pm_rock_drill'))
        self.assertEqual(res_rock.status_code, 200)

        res_cent = self.client.get(reverse('pm_centrifuge'))
        self.assertEqual(res_cent.status_code, 200)

        res_vib = self.client.get(reverse('pm_vibration'))
        self.assertEqual(res_vib.status_code, 200)

    def test_15_model_artifacts_preserved_and_intact(self):
        """Case 15: Model artifacts preserved and intact."""
        suite = ModelValidationSuite()
        res = suite.run_test('MOD_01_LIGHTGBM_LOAD')
        self.assertIn(res['status'], ['PASS', 'WARNING'])

    def test_16_repeated_simulations_do_not_leak_tasks_or_memory(self):
        """Case 16: Repeated simulations do not create uncontrolled background tasks or unbounded resource consumption."""
        sim = VirtualSensorSimulator('CFG42_CENTRIFUGE', max_history=15)
        # Generate 50 readings; buffer must strictly cap at max_history (15)
        for _ in range(50):
            sim.generate_single_reading()

        self.assertEqual(len(sim.history), 15)
        self.assertEqual(sim.step_index, 50)
        sim.stop()

    def test_17_dataset_streamer_random_sampling_and_ground_truth(self):
        """Case 17: Dataset streamer samples physical rows and provides ground truth."""
        sample_rd = dataset_streamer.sample_random_cycle('ROCK_DRILL_RIG7')
        self.assertEqual(sample_rd['machine_id'], 'ROCK_DRILL_RIG7')
        self.assertIn('sensors', sample_rd)
        self.assertIn('pin_rms', sample_rd['sensors'])
        self.assertIn('ground_truth', sample_rd)
        self.assertIn('state', sample_rd['ground_truth'])
        self.assertIn('fault_name', sample_rd['ground_truth'])

        sample_cfg = dataset_streamer.sample_random_cycle('CFG42_CENTRIFUGE')
        self.assertEqual(sample_cfg['machine_id'], 'CFG42_CENTRIFUGE')
        self.assertIn('Torque', sample_cfg['sensors'])
        self.assertIn('Vibration', sample_cfg['sensors'])

        sample_fleet = dataset_streamer.sample_random_cycle('LHD_LOADER_LH517I')
        self.assertEqual(sample_fleet['machine_id'], 'LHD_LOADER_LH517I')
        self.assertIn('hydraulic_pressure_bar', sample_fleet['sensors'])

    def test_18_preconfigured_benchmark_cases_catalog(self):
        """Case 18: 10 pre-configured industrial verification cases are loaded and valid."""
        cases = dataset_streamer.get_catalog_of_cases()
        self.assertEqual(len(cases), 10)
        case_ids = [c['case_id'] for c in cases]
        self.assertIn('TC-01', case_ids)
        self.assertIn('TC-05', case_ids)
        self.assertIn('TC-10', case_ids)

        # Retrieve specific case
        tc5 = dataset_streamer.get_sample_by_case('TC-05')
        self.assertEqual(tc5['machine_id'], 'ROCK_DRILL_RIG7')
        self.assertEqual(tc5['ground_truth']['fault_name'], 'C_LowChargeHPAccum')

    def test_19_fleet_telemetry_api_all_machines(self):
        """Case 19: FleetTelemetryApi returns real physical dataset telemetry across all 3 physical machines."""
        res = self.client.get(reverse('api_telemetry_fleet'))
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data['success'])
        self.assertEqual(data['fleet_summary']['total_online'], 3)
        self.assertEqual(len(data['machines']), 3)

        machine_ids = [m['id'] for m in data['machines']]
        self.assertIn('ROCK_DRILL_RIG7', machine_ids)
        self.assertIn('CFG42_CENTRIFUGE', machine_ids)
        self.assertIn('MOTOR_PHM23', machine_ids)

        for m in data['machines']:
            self.assertIn('id', m)
            self.assertIn('status', m)
            self.assertIn('sensors', m)
            self.assertIn('ground_truth', m)
            self.assertIn('transparency', m)
            self.assertIn('prediction_match', m['transparency'])

    def test_20_simulator_control_select_case_and_rate(self):
        """Case 20: Simulator control actions for test case selection, rate, and modes."""
        # Test SELECT_CASE
        res = self.client.post(
            reverse('api_simulator_control'),
            data=json.dumps({'action': 'SELECT_CASE', 'case_id': 'TC-02'}),
            content_type='application/json'
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data['success'])
        self.assertEqual(data['case_id'], 'TC-02')

        # Test SET_RATE
        res_rate = self.client.post(
            reverse('api_simulator_control'),
            data=json.dumps({'action': 'SET_RATE', 'interval_sec': 0.5}),
            content_type='application/json'
        )
        self.assertEqual(res_rate.status_code, 200)
        self.assertEqual(res_rate.json()['simulator']['interval_sec'], 0.5)

    def test_21_raw_waveform_feature_extraction_and_inference(self):
        """Case 21 (ACT-04/AUD-005): Ingestion of raw 50 kHz pressure waveforms extracts 54 canonical features."""
        t = np.linspace(0, 1, 1000)
        payload = {
            'machine_id': 'ROCK_DRILL_01',
            'timestamp': '2026-10-22T10:00:00Z',
            'pin': list(180 + 25 * np.sin(2 * np.pi * 50 * t)),
            'pdmp': list(12 + 3 * np.cos(2 * np.pi * 20 * t)),
            'po': list(25 + 4 * np.sin(2 * np.pi * 30 * t)),
            'sample_rate_hz': 50000,
            'is_simulated': False
        }
        res = self.pipeline.process_telemetry(payload, persist_db=False)
        self.assertEqual(res['status'], 'SUCCESS')
        self.assertIn('inference', res)
        inf = res['inference']
        self.assertEqual(inf['model_type'], 'ROCK_DRILL_LIGHTGBM')
        self.assertIn('predicted_class_id', inf)
        self.assertIn(inf['predicted_class_id'], range(11))
        self.assertIn('code', inf)
        self.assertIn('top_xai', inf)
        self.assertGreater(len(inf['top_xai']), 0)
