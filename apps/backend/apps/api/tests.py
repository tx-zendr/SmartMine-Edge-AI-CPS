import json
from django.test import TestCase, Client
from django.urls import reverse
from apps.workorders.models import WorkOrder

class ApiEndpointsTestCase(TestCase):
    def setUp(self):
        self.client = Client()

    def test_health_check_api(self):
        res = self.client.get(reverse('api_health'))
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data['status'], 'OPERATIONAL')
        self.assertIn('sampling_daq_khz', data)

    def test_predict_rock_drill_api(self):
        payload = {
            'machine_id': 'Validation Unit 7',
            'features': {'pin_band_10_25k': 0.32, 'po_median': 0.05}
        }
        from apps.pm.services import get_preset_test_cycles
        bad = self.client.post(reverse("api_predict_rock_drill"), payload, content_type="application/json")
        self.assertEqual(bad.status_code, 422)
        payload["features"] = get_preset_test_cycles()[0]["features"]
        res = self.client.post(
            reverse('api_predict_rock_drill'),
            data=json.dumps(payload),
            content_type='application/json'
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data['success'])
        self.assertIn('result', data)
        self.assertIn('alert_level', data['result'])

    def test_stream_centrifuge_api(self):
        payload = {
            'torque': 75.0,
            'vibration': 0.65,
            'temp_solid': 66.5,
            'temp_liquid': 60.9
        }
        res = self.client.post(
            reverse('api_stream_centrifuge'),
            data=json.dumps(payload),
            content_type='application/json'
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data['success'])
        self.assertIn('output', data)

    def test_calculate_fuel_api(self):
        payload = {
            'truck_model': 'RTH136',
            'payload_tons': 136.0,
            'haul_distance_km': 5.0,
            'elevation_lift_m': 80.0,
            'road_quality_index': 3
        }
        res = self.client.post(
            reverse('api_calculate_fuel'),
            data=json.dumps(payload),
            content_type='application/json'
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data['success'])
        self.assertIn('result', data)

    def test_dispatch_recommend_api(self):
        payload = {
            'shovel_id': 'SH001',
            'truck_key': 'KOM_980E',
            'haul_distance_km': 3.5,
            'current_queue_trucks': 1
        }
        res = self.client.post(
            reverse('api_dispatch_recommend'),
            data=json.dumps(payload),
            content_type='application/json'
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data['success'])
        self.assertIn('result', data)

    def test_work_orders_api_get_and_post(self):
        # Post
        post_payload = {
            'title': 'API Generated Order',
            'asset_id': 'Shovel SH001',
            'asset_type': 'SHOVEL',
            'subsystem': 'Hydraulic Crowd',
            'priority': 'WARNING',
            'description': 'Created via REST'
        }
        res_post = self.client.post(
            reverse('api_workorders'),
            data=json.dumps(post_payload),
            content_type='application/json'
        )
        self.assertEqual(res_post.status_code, 201)
        self.assertEqual(WorkOrder.objects.count(), 1)
        self.assertEqual(WorkOrder.objects.first().confidence, 0.0)

        # Get
        res_get = self.client.get(reverse('api_workorders'))
        self.assertEqual(res_get.status_code, 200)
        data = res_get.json()
        self.assertEqual(data['count'], 1)

    def test_work_orders_api_patch(self):
        wo = WorkOrder.objects.create(
            title='Kanban Initial Order',
            asset_id='Drill Rig 07',
            status='OPEN',
            priority='WARNING'
        )
        patch_payload = {
            'order_id': wo.order_id,
            'status': 'IN_PROGRESS'
        }
        res_patch = self.client.patch(
            reverse('api_workorders'),
            data=json.dumps(patch_payload),
            content_type='application/json'
        )
        self.assertEqual(res_patch.status_code, 200)
        data = res_patch.json()
        self.assertTrue(data['success'])
        self.assertEqual(data['status'], 'IN_PROGRESS')
        wo.refresh_from_db()
        self.assertEqual(wo.status, 'IN_PROGRESS')
