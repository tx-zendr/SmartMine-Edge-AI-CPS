import json
from pathlib import Path
from django.test import TestCase, Client
from django.urls import reverse
from apps.energy.services import calculate_fuel_consumption, get_energy_model
from apps.energy.models import FuelSimulationRecord

BASE_DIR = Path(__file__).resolve().parent.parent.parent

class EnergyModuleTestCase(TestCase):
    def setUp(self):
        self.client = Client()

    def test_calculate_fuel_models(self):
        # RTH136
        res_rth = calculate_fuel_consumption('RTH136', payload_tons=136.0, haul_distance_km=5.0, elevation_lift_m=80.0, road_quality_index=3)
        self.assertTrue(res_rth['sfc'] > 0.0)
        self.assertTrue(res_rth['total_fuel_liters'] > 0.0)
        self.assertTrue(res_rth['co2_kg'] > 0.0)

        # MT96L
        res_mt = calculate_fuel_consumption('MT96L', payload_tons=96.0, haul_distance_km=5.0, elevation_lift_m=80.0, road_quality_index=3)
        self.assertTrue(res_mt['sfc'] > 0.0)
        self.assertIn('model_source', res_mt)

    def test_road_quality_impact(self):
        res_poor = calculate_fuel_consumption('RTH136', 136.0, 5.0, 50.0, road_quality_index=1)
        res_good = calculate_fuel_consumption('RTH136', 136.0, 5.0, 50.0, road_quality_index=5)
        # Poor road quality should consume significantly more fuel
        self.assertTrue(res_poor['total_fuel_liters'] > res_good['total_fuel_liters'])
        self.assertTrue(res_poor['potential_savings_liters'] > 0.0)

    def test_energy_view_post(self):
        res = self.client.post(reverse('energy_dashboard'), {
            'truck_model': 'MT96L',
            'payload_tons': '96.0',
            'haul_distance_km': '4.2',
            'elevation_lift_m': '70.0',
            'road_quality_index': '2',
            'shift_name': 'Night Shift'
        })
        self.assertEqual(res.status_code, 200)
        self.assertEqual(FuelSimulationRecord.objects.count(), 1)
        record = FuelSimulationRecord.objects.first()
        self.assertEqual(record.truck_model, 'MT96L')

    def test_lightgbm_energy_model_artifact_and_inference(self):
        """ACT-08 / AUD-004: Verify trained LightGBM SFC regressor artifact and inference."""
        model = get_energy_model()
        self.assertIsNotNone(model, "Energy model artifact fuel_sfc_lightgbm.joblib must load successfully")

        res = calculate_fuel_consumption('RTH136', payload_tons=136.0, haul_distance_km=4.5, elevation_lift_m=110.0, road_quality_index=1)
        self.assertIn('sfc', res)
        self.assertGreaterEqual(res['sfc'], 0.02)
        self.assertLessEqual(res['sfc'], 0.12)
        self.assertIn('LightGBM', res['model_source'])

    def test_processed_dataset_integrity(self):
        """ACT-08 / AUD-004: Verify processed 292-shift parquet dataset exists and has 292 rows."""
        import os
        import pandas as pd
        env_data = os.environ.get('SMARTMINE_DATASETS_DIR', '').strip()
        candidates = [
            Path(env_data) / 'processed' / 'energy' / 'fuel_consumption_292_shifts_cleaned.parquet' if env_data else None,
            Path(env_data) / 'fuel_consumption_292_shifts_cleaned.parquet' if env_data else None,
            BASE_DIR.parent.parent / 'data' / 'processed' / 'energy' / 'fuel_consumption_292_shifts_cleaned.parquet',
            BASE_DIR / 'data' / 'processed' / 'energy' / 'fuel_consumption_292_shifts_cleaned.parquet',
        ]
        parquet_path = next((p for p in candidates if p is not None and p.exists()), candidates[-1])
        self.assertTrue(parquet_path.exists(), f"Processed dataset must exist at {parquet_path}")
        df = pd.read_parquet(parquet_path)
        self.assertEqual(len(df), 292)
        self.assertIn('sfc_liters_per_km_ton', df.columns)
        self.assertIn('vehicle_model', df.columns)
        self.assertEqual(int(df['mileage_km'].isna().sum()), 160)
        self.assertEqual(int(df['actual_fuel_liters'].isna().sum()), 143)

    def test_calculate_fuel_api_endpoint(self):
        """ACT-08: Verify /api/calculate/fuel/ returns ML predicted SFC in JSON payload."""
        payload = {
            'truck_model': 'RTH136',
            'payload_tons': 136.0,
            'haul_distance_km': 4.5,
            'elevation_lift_m': 110.0,
            'road_quality_index': 1
        }
        res = self.client.post(
            reverse('api_calculate_fuel'),
            data=json.dumps(payload),
            content_type='application/json'
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data['success'])
        self.assertIn('sfc', data['result'])
        self.assertGreater(data['result']['total_fuel_liters'], 0.0)

    def test_ml_not_scaled_twice(self):
        from unittest.mock import patch
        with patch("apps.energy.services.get_energy_model") as get:
            get.return_value.predict.return_value = [0.05]
            r = calculate_fuel_consumption("RTH136", 100, 2, 110, 1)
            self.assertEqual(r["total_fuel_liters"], 10)
            self.assertIsNone(calculate_fuel_consumption("RTH136", 100, 2, 110, 5)["sfc_ml"])

    def test_invalid_fuel_inputs(self):
        for payload in [0, -1, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                calculate_fuel_consumption("RTH136", payload, 2, 110, 1)

    def test_missing_or_broken_model_is_unavailable(self):
        from unittest.mock import patch
        with patch("apps.energy.services.get_energy_model") as loader:
            loader.return_value.predict.return_value = [float("nan")]
            with self.assertRaises(RuntimeError):
                calculate_fuel_consumption("RTH136", 100, 2, 110, 1)
            loader.return_value = None
            with self.assertRaises(RuntimeError):
                calculate_fuel_consumption("RTH136", 100, 2, 110, 1)
            res = self.client.post(reverse("energy_dashboard"), {
                "truck_model": "RTH136",
                "payload_tons": "136.0",
                "haul_distance_km": "4.5",
                "elevation_lift_m": "110.0",
                "road_quality_index": "1",
                "shift_name": "Day Shift",
            })
            self.assertEqual(res.status_code, 503)
            self.assertIn(b"unavailable", res.content.lower())
