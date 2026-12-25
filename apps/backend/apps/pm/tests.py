from django.test import TestCase, Client
from django.urls import reverse
from apps.pm.services import classify_rock_drill_cycle, get_preset_test_cycles
from apps.pm.centrifuge_service import run_streaming_step
from apps.pm.models import PMInferenceRecord, CentrifugeStreamEvent

class PMServiceAndViewsTestCase(TestCase):
    def setUp(self):
        self.client = Client()

    def test_classify_nominal_preset(self):
        presets = get_preset_test_cycles()
        nominal = presets[0]
        res = classify_rock_drill_cycle(nominal['features'], machine_id='Machine 3')
        self.assertIn('predicted_class_id', res)
        self.assertIn('confidence_pct', res)
        self.assertIn('alert_level', res)
        self.assertEqual(res["xai_method"], "TreeSHAP")
        self.assertTrue(all("shap_value" in row for row in res["top_xai"]))
        self.assertEqual(len(res["top_xai"]), 6)
        self.assertTrue(res['confidence_pct'] >= 0.0)

    def test_classify_fault_accum(self):
        presets = get_preset_test_cycles()
        accum = presets[1]
        res = classify_rock_drill_cycle(accum['features'], machine_id='Unit 7')
        self.assertIn('predicted_class_id', res)
        self.assertEqual(res['code'], 'C')
        self.assertEqual(res['alert_level'], 'Critical')

    def test_rock_drill_view_get_and_post(self):
        # GET
        get_res = self.client.get(reverse('pm_rock_drill'))
        self.assertEqual(get_res.status_code, 200)

        # POST with preset
        post_res = self.client.post(reverse('pm_rock_drill'), {
            'preset_id': 'FAULT_HP_ACCUM',
            'machine_id': 'Validation Unit 7',
            'cycle_id': 'TEST-CYC-999'
        })
        self.assertEqual(post_res.status_code, 200)
        self.assertEqual(PMInferenceRecord.objects.count(), 1)
        record = PMInferenceRecord.objects.first()
        self.assertEqual(record.machine_individual, 'Validation Unit 7')
        self.assertEqual(record.alert_level, 'Critical')

    def test_centrifuge_streaming_step(self):
        step_out = run_streaming_step(torque=72.0, vibration=0.60, temp_solid=66.0, temp_liquid=60.5)
        self.assertIn('state', step_out)
        self.assertIn('regime', step_out)
        self.assertIn('composite_score', step_out)

    def test_centrifuge_view_post(self):
        res = self.client.post(reverse('pm_centrifuge'), {
            'torque': '75.0',
            'vibration': '0.70',
            'temp_solid': '67.0',
            'temp_liquid': '61.0'
        })
        self.assertEqual(res.status_code, 200)
        self.assertEqual(CentrifugeStreamEvent.objects.count(), 1)

    def test_vibration_view_get(self):
        res = self.client.get(reverse('pm_vibration'))
        self.assertEqual(res.status_code, 200)
        self.assertContains(res, 'Vibration')

    def test_rock_drill_view_missing_model_operator_error(self):
        from unittest.mock import patch
        with patch('apps.pm.services.get_lightgbm_model', return_value=None):
            res = self.client.get(reverse('pm_rock_drill'))
            self.assertEqual(res.status_code, 503)
            self.assertContains(res, 'MODEL UNAVAILABLE', status_code=503)

    def test_telemetry_concurrent_ingestion_and_stale_gap(self):
        from concurrent.futures import ThreadPoolExecutor
        import threading
        from apps.pm.telemetry_pipeline import TelemetryPipeline

        pipeline = TelemetryPipeline(max_gap_seconds=120.0)
        sensors = {
            'Torque': 72.0,
            'Vibration': 0.60,
            'Bearing_Temp_SolidEnd': 66.0,
            'Bearing_Temp_LiquidEnd': 60.5,
        }

        # Deterministic barrier-synchronized stream workers (events 0..3 per stream ordered chronologically)
        stream_barriers = {0: threading.Lock(), 1: threading.Lock()}
        stream_events = {
            s: [(t, f'2026-12-24T10:{(s + 2 * t):02d}:00Z') for t in range(4)]
            for s in (0, 1)
        }

        def submit_stream(stream_idx):
            out = []
            with stream_barriers[stream_idx]:
                for _, ts in stream_events[stream_idx]:
                    out.append(pipeline.process_telemetry(
                        {
                            'machine_id': f'CFG42_STREAM_{stream_idx}',
                            'channel': 'main',
                            'timestamp': ts,
                            'is_simulated': True,
                            'sensors': sensors,
                        },
                        persist_db=False,
                    ))
            return out

        with ThreadPoolExecutor(max_workers=2) as pool:
            res_lists = list(pool.map(submit_stream, [0, 1]))
        results = [r for sub in res_lists for r in sub]

        self.assertEqual(sum(1 for r in results if r['status'] == 'SUCCESS'), 8)
        self.assertEqual(pipeline.get_pipeline_stats()['successful_inferences'], 8)
        # Before gap: stream 0 reached step 4 and cleared warm-up
        self.assertEqual(res_lists[0][-1]['inference']['alert_state'], 'NORMAL')

        # Explicit out-of-order rejection
        ooo_res = pipeline.process_telemetry(
            {
                'machine_id': 'CFG42_STREAM_0',
                'channel': 'main',
                'timestamp': '2026-12-24T10:01:00Z',
                'is_simulated': True,
                'sensors': sensors,
            },
            persist_db=False,
        )
        self.assertEqual(ooo_res['status'], 'REJECTED')
        self.assertIn('Out-of-order', ooo_res['error'])

        # Stale gap (>120s) clears history buffer and withholds NORMAL (returns WARMING_UP)
        gap_res = pipeline.process_telemetry(
            {
                'machine_id': 'CFG42_STREAM_0',
                'channel': 'main',
                'timestamp': '2026-12-24T10:20:00Z',
                'is_simulated': True,
                'sensors': sensors,
            },
            persist_db=False,
        )
        self.assertEqual(gap_res['status'], 'SUCCESS')
        self.assertTrue(gap_res['stale_gap'])
        self.assertGreater(gap_res['gap_seconds'], 120.0)
        self.assertTrue(gap_res['inference']['warm_up_reset'])
        self.assertEqual(gap_res['inference']['step_index'], 1)
        self.assertEqual(gap_res['inference']['alert_state'], 'WARMING_UP')

    def test_telemetry_bool_rejection_channel_isolation_and_error_retry(self):
        from unittest.mock import patch
        from apps.pm.telemetry_pipeline import TelemetryPipeline

        pipeline = TelemetryPipeline()
        sensors = {
            'Torque': 72.0,
            'Vibration': 0.60,
            'Bearing_Temp_SolidEnd': 66.0,
            'Bearing_Temp_LiquidEnd': 60.5,
        }
        # Bool must be rejected cleanly
        bool_res = pipeline.process_telemetry(
            {
                'machine_id': 'CFG42_BOOL_TEST',
                'timestamp': '2026-12-24T11:00:00Z',
                'is_simulated': True,
                'sensors': dict(sensors, Torque=True),
            },
            persist_db=False,
        )
        self.assertEqual(bool_res['status'], 'REJECTED')

        # Channel isolation permits independent channels with identical timestamp
        for ch in ('A', 'B'):
            r = pipeline.process_telemetry(
                {
                    'machine_id': 'CFG42_CH_ISO',
                    'channel': ch,
                    'timestamp': '2026-12-24T11:00:00Z',
                    'is_simulated': True,
                    'sensors': sensors,
                },
                persist_db=False,
            )
            self.assertEqual(r['status'], 'SUCCESS')

        # Failed inference must NOT advance prev_timestamps; retrying identical timestamp must succeed
        from apps.pm.services import get_preset_test_cycles
        drill_feats = get_preset_test_cycles()[0]['features']
        ts_retry = '2026-12-24T11:05:00Z'
        with patch('apps.pm.telemetry_pipeline.classify_rock_drill_cycle', side_effect=RuntimeError('Simulated failure')):
            err_res = pipeline.process_telemetry(
                {
                    'machine_id': 'ROCK_DRILL_RETRY',
                    'timestamp': ts_retry,
                    'is_simulated': True,
                    'features': drill_feats,
                },
                persist_db=False,
            )
        self.assertEqual(err_res['status'], 'ERROR')

        ok_res = pipeline.process_telemetry(
            {
                'machine_id': 'ROCK_DRILL_RETRY',
                'timestamp': ts_retry,
                'is_simulated': True,
                'features': drill_feats,
            },
            persist_db=False,
        )
        self.assertEqual(ok_res['status'], 'SUCCESS')

    def test_missing_datasets_fail_closed_in_streamer_and_fleet_api(self):
        import os
        import tempfile
        from pathlib import Path
        from apps.pm import dataset_streamer as ds_mod

        with tempfile.TemporaryDirectory() as tmpdir:
            orig_base = ds_mod.BASE_DIR
            orig_repo = os.environ.get('SMARTMINE_REPO_ROOT')
            orig_data = os.environ.get('SMARTMINE_DATASETS_DIR')
            try:
                ds_mod.BASE_DIR = Path(tmpdir)
                os.environ['SMARTMINE_REPO_ROOT'] = str(Path(tmpdir) / 'no_repo')
                os.environ['SMARTMINE_DATASETS_DIR'] = str(Path(tmpdir) / 'no_data')
                ds_mod.dataset_streamer.reload()

                s_rd = ds_mod.dataset_streamer.sample_random_cycle('ROCK_DRILL_RIG7')
                self.assertFalse(s_rd['online'])
                self.assertEqual(s_rd['dataset_source']['source_kind'], 'UNAVAILABLE')
                self.assertIsNone(s_rd['dataset_source']['file'])

                res = self.client.get(reverse('api_telemetry_fleet'))
                self.assertEqual(res.status_code, 200)
                body = res.json()
                self.assertEqual(body['fleet_summary']['total_online'], 0)
                self.assertEqual(body['fleet_summary']['mode'], 'UNAVAILABLE')
                self.assertIsNone(body['fleet_summary']['match_rate_pct'])
                self.assertTrue(all(not m['online'] and m['status'] == 'UNAVAILABLE' for m in body['machines']))
            finally:
                ds_mod.BASE_DIR = orig_base
                if orig_repo is None:
                    os.environ.pop('SMARTMINE_REPO_ROOT', None)
                else:
                    os.environ['SMARTMINE_REPO_ROOT'] = orig_repo
                if orig_data is None:
                    os.environ.pop('SMARTMINE_DATASETS_DIR', None)
                else:
                    os.environ['SMARTMINE_DATASETS_DIR'] = orig_data
                ds_mod.dataset_streamer.reload()

    def test_pm_views_reject_invalid_overrides_and_unknown_presets(self):
        bad_preset = self.client.post(reverse('pm_rock_drill'), {'preset_id': 'NONEXISTENT_PRESET'})
        self.assertEqual(bad_preset.status_code, 400)

        bad_nan_cfg = self.client.post(
            reverse('pm_centrifuge'),
            {'torque': 'nan', 'vibration': '0.6', 'temp_solid': '65.0', 'temp_liquid': '60.0'},
        )
        self.assertEqual(bad_nan_cfg.status_code, 400)

    def test_telemetry_restart_durability(self):
        from apps.pm.telemetry_pipeline import TelemetryPipeline

        sensors = {
            'Torque': 73.0,
            'Vibration': 0.61,
            'Bearing_Temp_SolidEnd': 66.1,
            'Bearing_Temp_LiquidEnd': 60.6,
        }
        p1 = TelemetryPipeline()
        res1 = p1.process_telemetry(
            {
                'machine_id': 'CFG42_CENTRIFUGE',
                'timestamp': '2026-12-24T12:00:00Z',
                'is_simulated': False,
                'sensors': sensors,
            },
            persist_db=True,
        )
        self.assertEqual(res1['status'], 'SUCCESS')

        # Simulate fresh pipeline instance after restart
        p2 = TelemetryPipeline()
        res_dup = p2.process_telemetry(
            {
                'machine_id': 'CFG42_CENTRIFUGE',
                'timestamp': '2026-12-24T12:00:00Z',
                'is_simulated': False,
                'sensors': sensors,
            },
            persist_db=True,
        )
        self.assertEqual(res_dup['status'], 'REJECTED')
        self.assertIn('Duplicate/stale timestamp', res_dup['error'])
