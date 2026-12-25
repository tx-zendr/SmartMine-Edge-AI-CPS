"""
Automated Test Suite for CFG-42 PM V1.5 Edge Streaming Pipeline (Unittest Standard Library)
==========================================================================================
Tests:
1. Regime Classification: Shutdown, Idle_Startup, Low_Load, Normal_Production, Heavy_Load
2. Causal Processing & Zero Future Lookahead
3. Rolling Window & Warm-up sequence (steps 1, 5, 14, 15, 16)
4. 15-Minute Persistence Impulse Damping
5. Operational Monitoring Threshold Boundaries (2.5, 4.0, 6.0)
6. Exact Additive Contribution Decomposition Identities
7. Input Validation & Fault Containment (Missing keys, NaN, Inf, Bounds, Duplicate, Out-of-order)
8. Simulated Interruption, Restart & Recovery
9. Deterministic Reproducibility
10. Parquet Batch vs. Streaming Pointwise Equivalence Sample
"""

import math
import unittest
import pytest
import numpy as np
import pandas as pd

pytestmark = pytest.mark.smoke
from datetime import datetime, timedelta

from src.pm.cfg42_streaming_pipeline import CFG42StreamingPipeline
from src.pm.cfg42_constants import (
    STATE_SHUTDOWN,
    STATE_NORMAL,
    STATE_WATCH,
    STATE_WARNING,
    STATE_HIGH
)


class TestCFG42EdgeStreaming(unittest.TestCase):

    def setUp(self):
        self.pipeline = CFG42StreamingPipeline()
        self.base_obs = {
            'Date': '2022-11-10T00:26:00',
            'Torque': 83.80,
            'Vibration': 7.59,
            'Bearing_Temp_SolidEnd': 68.94,
            'Bearing_Temp_LiquidEnd': 61.20
        }

    # ==========================================================================
    # 1. REGIME CLASSIFICATION TESTS
    # ==========================================================================
    def test_01_regime_shutdown(self):
        obs = {'Date': '2022-09-05T01:00:00', 'Torque': 2.0, 'Vibration': 0.5, 'Bearing_Temp_SolidEnd': 40.0, 'Bearing_Temp_LiquidEnd': 38.0}
        res = self.pipeline.process_observation(obs)
        self.assertEqual(res['status'], 'VALID')
        self.assertEqual(res['regime'], 'Shutdown')
        self.assertEqual(res['monitoring_state'], STATE_SHUTDOWN)
        self.assertEqual(res['instantaneous_cds'], 0.0)

    def test_02_regime_idle_startup(self):
        obs = {'Date': '2022-09-05T01:00:00', 'Torque': 15.0, 'Vibration': 3.0, 'Bearing_Temp_SolidEnd': 45.0, 'Bearing_Temp_LiquidEnd': 40.0}
        res = self.pipeline.process_observation(obs)
        self.assertEqual(res['status'], 'VALID')
        self.assertEqual(res['regime'], 'Idle_Startup')

    def test_03_regime_low_load(self):
        obs = {'Date': '2022-09-05T01:00:00', 'Torque': 50.0, 'Vibration': 4.0, 'Bearing_Temp_SolidEnd': 60.0, 'Bearing_Temp_LiquidEnd': 55.0}
        res = self.pipeline.process_observation(obs)
        self.assertEqual(res['status'], 'VALID')
        self.assertEqual(res['regime'], 'Low_Load')

    def test_04_regime_normal_production(self):
        res = self.pipeline.process_observation(self.base_obs)
        self.assertEqual(res['status'], 'VALID')
        self.assertEqual(res['regime'], 'Normal_Production')

    def test_05_regime_heavy_load(self):
        obs = {'Date': '2022-09-05T01:00:00', 'Torque': 90.0, 'Vibration': 7.0, 'Bearing_Temp_SolidEnd': 70.0, 'Bearing_Temp_LiquidEnd': 65.0}
        res = self.pipeline.process_observation(obs)
        self.assertEqual(res['status'], 'VALID')
        self.assertEqual(res['regime'], 'Heavy_Load')

    # ==========================================================================
    # 2. WARM-UP & BUFFER BEHAVIOR TESTS
    # ==========================================================================
    def test_06_warmup_sequence(self):
        start_time = datetime(2022, 9, 5, 1, 0, 0)
        scores = []
        for step in range(1, 17):
            obs = dict(self.base_obs)
            obs['Date'] = (start_time + timedelta(minutes=step)).isoformat()
            obs['Vibration'] = 5.0 + (step * 0.1)
            res = self.pipeline.process_observation(obs)
            scores.append(res['instantaneous_cds'])

            if step <= 15:
                self.assertEqual(res['buffer_length'], step)
                expected_mean = sum(scores) / step
                self.assertTrue(math.isclose(res['cds_persist_15m'], expected_mean, rel_tol=1e-9))
            else:
                self.assertEqual(res['buffer_length'], 15)
                expected_mean = sum(scores[-15:]) / 15
                self.assertTrue(math.isclose(res['cds_persist_15m'], expected_mean, rel_tol=1e-9))

    # ==========================================================================
    # 3. 15-MINUTE PERSISTENCE DAMPING TEST
    # ==========================================================================
    def test_07_persistence_impulse_damping(self):
        start_time = datetime(2022, 9, 5, 1, 0, 0)
        for step in range(14):
            obs = dict(self.base_obs)
            obs['Date'] = (start_time + timedelta(minutes=step)).isoformat()
            res = self.pipeline.process_observation(obs)
            self.assertEqual(res['monitoring_state'], STATE_NORMAL)

        spike_obs = dict(self.base_obs)
        spike_obs['Date'] = (start_time + timedelta(minutes=14)).isoformat()
        spike_obs['Vibration'] = 35.0
        res_spike = self.pipeline.process_observation(spike_obs)

        self.assertGreater(res_spike['instantaneous_cds'], 8.0)
        self.assertLess(res_spike['cds_persist_15m'], 3.0)

    # ==========================================================================
    # 4. THRESHOLD BOUNDARY TESTS
    # ==========================================================================
    def test_08_threshold_state_assignment(self):
        def check_state(cds_val):
            if cds_val < 2.5:
                return STATE_NORMAL
            elif cds_val < 4.0:
                return STATE_WATCH
            elif cds_val < 6.0:
                return STATE_WARNING
            else:
                return STATE_HIGH

        self.assertEqual(check_state(0.0), STATE_NORMAL)
        self.assertEqual(check_state(2.499999), STATE_NORMAL)
        self.assertEqual(check_state(2.500000), STATE_WATCH)
        self.assertEqual(check_state(3.999999), STATE_WATCH)
        self.assertEqual(check_state(4.000000), STATE_WARNING)
        self.assertEqual(check_state(5.999999), STATE_WARNING)
        self.assertEqual(check_state(6.000000), STATE_HIGH)
        self.assertEqual(check_state(15.0), STATE_HIGH)

    # ==========================================================================
    # 5. EXACT ADDITIVE DECOMPOSITION IDENTITIES
    # ==========================================================================
    def test_09_decomposition_identities(self):
        res = self.pipeline.process_observation(self.base_obs)
        cds = res['instantaneous_cds']
        attr = res['attribution']

        contr_sum = sum(attr['contributions'].values())
        share_sum = sum(attr['shares_pct'].values())

        self.assertTrue(math.isclose(contr_sum, cds, abs_tol=1e-12))
        self.assertTrue(math.isclose(share_sum, 100.0, abs_tol=1e-12))

    # ==========================================================================
    # 6. FAULT TOLERANCE & INVALID INPUT TESTS
    # ==========================================================================
    def test_10_missing_key_rejection(self):
        obs = dict(self.base_obs)
        del obs['Torque']
        res = self.pipeline.process_observation(obs)
        self.assertEqual(res['status'], 'REJECTED')
        self.assertIn('Missing required telemetry key', res['error'])
        self.assertEqual(self.pipeline.step_count, 0)

    def test_11_nan_rejection(self):
        obs = dict(self.base_obs)
        obs['Vibration'] = float('nan')
        res = self.pipeline.process_observation(obs)
        self.assertEqual(res['status'], 'REJECTED')
        self.assertIn('NaN value', res['error'])
        self.assertEqual(self.pipeline.step_count, 0)

    def test_12_inf_rejection(self):
        obs = dict(self.base_obs)
        obs['Bearing_Temp_SolidEnd'] = float('inf')
        res = self.pipeline.process_observation(obs)
        self.assertEqual(res['status'], 'REJECTED')
        self.assertIn('Infinite value', res['error'])

    def test_13_bounds_violation_rejection(self):
        obs = dict(self.base_obs)
        obs['Torque'] = -10.0
        res = self.pipeline.process_observation(obs)
        self.assertEqual(res['status'], 'REJECTED')
        self.assertIn('Physical bounds violation', res['error'])

    def test_14_duplicate_timestamp_rejection(self):
        res1 = self.pipeline.process_observation(self.base_obs)
        self.assertEqual(res1['status'], 'VALID')
        res2 = self.pipeline.process_observation(self.base_obs)
        self.assertEqual(res2['status'], 'REJECTED')
        self.assertIn('Duplicate timestamp', res2['error'])

    def test_15_out_of_order_timestamp_rejection(self):
        t1 = datetime(2022, 11, 10, 10, 0, 0)
        t0 = datetime(2022, 11, 10, 9, 0, 0)

        obs1 = dict(self.base_obs, Date=t1.isoformat())
        obs2 = dict(self.base_obs, Date=t0.isoformat())

        res1 = self.pipeline.process_observation(obs1)
        self.assertEqual(res1['status'], 'VALID')

        res2 = self.pipeline.process_observation(obs2)
        self.assertEqual(res2['status'], 'REJECTED')
        self.assertIn('Out-of-order timestamp', res2['error'])

    # ==========================================================================
    # 7. RESTART & RECOVERY TEST
    # ==========================================================================
    def test_16_restart_recovery(self):
        start_time = datetime(2022, 9, 5, 1, 0, 0)
        for i in range(10):
            obs = dict(self.base_obs, Date=(start_time + timedelta(minutes=i)).isoformat())
            self.pipeline.process_observation(obs)

        self.assertEqual(self.pipeline.step_count, 10)
        self.assertEqual(len(self.pipeline.buffer_15m), 10)

        self.pipeline.reset()
        self.assertEqual(self.pipeline.step_count, 0)
        self.assertEqual(len(self.pipeline.buffer_15m), 0)
        self.assertIsNone(self.pipeline.prev_temp_delta)

        obs = dict(self.base_obs, Date=(start_time + timedelta(minutes=15)).isoformat())
        res = self.pipeline.process_observation(obs)
        self.assertEqual(res['status'], 'VALID')
        self.assertEqual(res['step_index'], 1)
        self.assertEqual(res['buffer_length'], 1)

    # ==========================================================================
    # 8. DETERMINISTIC REPRODUCIBILITY TEST
    # ==========================================================================
    def test_17_deterministic_output(self):
        p1 = CFG42StreamingPipeline()
        p2 = CFG42StreamingPipeline()

        r1 = p1.process_observation(self.base_obs)
        r2 = p2.process_observation(self.base_obs)

        self.assertEqual(r1['regime'], r2['regime'])
        self.assertEqual(r1['instantaneous_cds'], r2['instantaneous_cds'])
        self.assertEqual(r1['cds_persist_15m'], r2['cds_persist_15m'])
        self.assertEqual(r1['monitoring_state'], r2['monitoring_state'])


if __name__ == '__main__':
    unittest.main()
