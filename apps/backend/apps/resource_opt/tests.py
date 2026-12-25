import json
from django.test import TestCase, Client
from django.urls import reverse
from apps.resource_opt.services import (
    calculate_dispatch_assignment,
    solve_dispatch_optimization
)
from apps.resource_opt.models import DispatchSimulationRecord

class ResourceOptTestCase(TestCase):
    def setUp(self):
        self.client = Client()

    def test_calculate_dispatch_optimal(self):
        res = calculate_dispatch_assignment('SH001', 'KOM_980E', haul_distance_km=3.0, current_queue_trucks=1)
        self.assertIn('match_factor', res)
        self.assertIn('total_cycle_mins', res)
        self.assertIn('status', res)
        self.assertTrue(res['total_cycle_mins'] > 0.0)

    def test_queue_congestion_detection(self):
        res_congested = calculate_dispatch_assignment('SH001', 'KOM_980E', haul_distance_km=3.0, current_queue_trucks=4)
        self.assertEqual(res_congested['status'], 'CONGESTION WARNING')
        self.assertTrue(res_congested['queue_wait_mins'] > 0.0)

    def test_resource_view_post(self):
        res = self.client.post(reverse('resource_dashboard'), {
            'shovel_id': 'SH002',
            'truck_key': 'CAT_797F',
            'haul_distance_km': '3.8',
            'current_queue_trucks': '0'
        })
        self.assertEqual(res.status_code, 200)
        self.assertEqual(DispatchSimulationRecord.objects.count(), 1)

    def test_solve_dispatch_optimization_highs_solver(self):
        """ACT-07: Verify SciPy HiGHS LP solver converges and allocates fleet accurately."""
        res = solve_dispatch_optimization(total_fleet_trucks=19)
        self.assertIn(res['status'], ['OPTIMAL', 'FEASIBLE'])
        self.assertEqual(res['total_fleet_trucks'], 19)
        self.assertIn('circuits', res)
        self.assertEqual(len(res['circuits']), 3)

        total_assigned = sum(c['assigned_trucks'] for c in res['circuits'].values())
        self.assertEqual(total_assigned, 19)
        self.assertGreater(res['total_production_tph'], 1000.0)
        self.assertGreater(res['average_match_factor'], 0.5)

    def test_solve_dispatch_optimization_distance_sensitivity(self):
        """ACT-07: Verify that varying pit distances logically alters truck allocation."""
        circuits_short = {
            'SH001': {'shovel_id': 'SH001', 'haul_distance_km': 1.5, 'min_trucks': 1, 'max_trucks': 14},
            'SH002': {'shovel_id': 'SH002', 'haul_distance_km': 4.0, 'min_trucks': 1, 'max_trucks': 14},
            'SH003': {'shovel_id': 'SH003', 'haul_distance_km': 4.0, 'min_trucks': 1, 'max_trucks': 14}
        }
        res_short = solve_dispatch_optimization(circuits_data=circuits_short, total_fleet_trucks=18)
        trucks_sh001_short = res_short['circuits']['SH001']['assigned_trucks']

        circuits_long = {
            'SH001': {'shovel_id': 'SH001', 'haul_distance_km': 6.0, 'min_trucks': 1, 'max_trucks': 14},
            'SH002': {'shovel_id': 'SH002', 'haul_distance_km': 2.0, 'min_trucks': 1, 'max_trucks': 14},
            'SH003': {'shovel_id': 'SH003', 'haul_distance_km': 2.0, 'min_trucks': 1, 'max_trucks': 14}
        }
        res_long = solve_dispatch_optimization(circuits_data=circuits_long, total_fleet_trucks=18)
        trucks_sh001_long = res_long['circuits']['SH001']['assigned_trucks']

        self.assertGreater(trucks_sh001_long, trucks_sh001_short)

    def test_dispatch_optimize_api_endpoints(self):
        """ACT-07: Verify dispatch optimize API handles POST with JSON payload."""
        payload = {
            'action': 'OPTIMIZE',
            'total_fleet_trucks': 16,
            'truck_key': 'KOM_980E'
        }
        res1 = self.client.post(
            reverse('api_dispatch_optimize'),
            data=json.dumps(payload),
            content_type='application/json'
        )
        self.assertEqual(res1.status_code, 200)
        data1 = res1.json()
        self.assertTrue(data1['success'])
        self.assertEqual(data1['result']['total_fleet_trucks'], 16)

        res2 = self.client.post(
            reverse('api_dispatch_recommend'),
            data=json.dumps(payload),
            content_type='application/json'
        )
        self.assertEqual(res2.status_code, 200)
        data2 = res2.json()
        self.assertTrue(data2['success'])
        self.assertEqual(data2['result']['total_fleet_trucks'], 16)

    def test_health_aware_dispatch_nominal_and_derated(self):
        """Stage 4 (IMP-001): Verify machine health derating logic and payload reduction."""
        from apps.resource_opt.services import calculate_health_aware_dispatch

        # 1. Nominal healthy truck
        r_healthy = calculate_health_aware_dispatch('TRK-101', 'KOM_980E', 'SH001', 3.5, 85.0, 'Healthy', 1.0)
        self.assertEqual(r_healthy['derate_pct'], 0.0)
        self.assertEqual(r_healthy['effective_payload_tons'], 360.0)
        self.assertFalse(r_healthy['is_grounded'])
        self.assertEqual(r_healthy['route_status'], 'PERMITTED_ALL_ROUTES')

        # 2. Incipient pitting: 10% derate
        r_incipient = calculate_health_aware_dispatch('TRK-102', 'KOM_980E', 'SH001', 3.5, 60.0, 'Incipient Pitting', 0.85)
        self.assertEqual(r_incipient['derate_pct'], 10.0)
        self.assertEqual(r_incipient['effective_payload_tons'], 324.0)
        self.assertFalse(r_incipient['is_grounded'])

        # 3. Moderate pitting on steep ramp: Prohibited
        r_moderate = calculate_health_aware_dispatch('TRK-103', 'KOM_980E', 'SH001', 3.5, 85.0, 'Moderate Pitting', 0.55)
        self.assertEqual(r_moderate['derate_pct'], 20.0)
        self.assertEqual(r_moderate['effective_payload_tons'], 288.0)
        self.assertEqual(r_moderate['route_status'], 'PROHIBITED_STEEP_RAMPS')

        # 4. Severe spalling: Grounded
        r_severe = calculate_health_aware_dispatch('TRK-104', 'KOM_980E', 'SH001', 3.5, 85.0, 'Severe Spalling', 0.20)
        self.assertEqual(r_severe['derate_pct'], 100.0)
        self.assertEqual(r_severe['effective_payload_tons'], 0.0)
        self.assertTrue(r_severe['is_grounded'])

        # 5. Unassessed / unknown health holds dispatch for review
        r_unassessed = calculate_health_aware_dispatch('TRK-105', 'KOM_980E', 'SH001', 3.5, 85.0, 'UNASSESSED', None)
        self.assertEqual(r_unassessed['route_status'], 'HOLD_UNASSESSED_HEALTH')
        self.assertTrue(r_unassessed['requires_human_review'])
        self.assertEqual(r_unassessed['effective_payload_tons'], 0.0)

        with self.assertRaises(ValueError):
            calculate_health_aware_dispatch('', 'KOM_980E', 'SH001', 3.5, 85.0, 'Healthy', 1.0)
        with self.assertRaises(ValueError):
            calculate_health_aware_dispatch('TRK-106', 'UNKNOWN_TRUCK', 'SH001', 3.5, 85.0, 'Healthy', 1.0)

    def test_shovel_breakdown_event_rescheduling(self):
        """Stage 4 (IMP-002): Verify event-triggered shovel trip grounds unit and reallocates trucks via LP."""
        from apps.resource_opt.services import handle_shovel_breakdown_event

        res = handle_shovel_breakdown_event('SH001', reason="Electric Rope Motor Trip", total_fleet_trucks=19)
        self.assertEqual(res['status'], 'REALLOCATION_OPTIMAL')
        self.assertEqual(res['failed_shovel_id'], 'SH001')
        self.assertGreater(res['diverted_trucks_count'], 0)
        self.assertEqual(res['active_backup_shovels'], 2)
        self.assertGreater(res['recovered_fleet_production_tph'], 2000.0)
        self.assertGreater(res['queue_backlog_avoided_mins'], 10.0)

        # Confirm work order was automatically generated with unassessed ML confidence 0.0
        self.assertIsNotNone(res['work_order_id'])

    def test_eco_speed_advisory_profiling(self):
        """Stage 4 (Item 4.3): Verify eco-speed idle avoidance is strictly bounded and monetary/CO2 totals are disabled."""
        from apps.resource_opt.services import calculate_eco_speed_profile

        # Case A: No queue -> Nominal speed
        r_no_q = calculate_eco_speed_profile('SH001', 'KOM_980E', 3.5, current_queue_trucks=0)
        self.assertEqual(r_no_q['eco_speed_kmh'], r_no_q['nominal_speed_kmh'])
        self.assertEqual(r_no_q['fuel_saved_per_cycle_liters'], 0.0)
        self.assertIsNone(r_no_q['shift_inr_saved'])
        self.assertIsNone(r_no_q['shift_co2_avoided_kg'])

        # Case B: Short 1 km haul floored at 18 km/h only adds ~1.19 min travel delay -> capped even at queue=10
        r_1km_q1 = calculate_eco_speed_profile('SH001', 'KOM_980E', 1.0, current_queue_trucks=1)
        r_1km_q10 = calculate_eco_speed_profile('SH001', 'KOM_980E', 1.0, current_queue_trucks=10)
        self.assertLessEqual(r_1km_q1['avoided_idle_wait_mins'], r_1km_q1['added_travel_mins'] + 1e-6)
        self.assertAlmostEqual(r_1km_q1['avoided_idle_wait_mins'], 1.19, places=2)
        self.assertAlmostEqual(r_1km_q10['avoided_idle_wait_mins'], 1.19, places=2)
        self.assertFalse(r_1km_q10['queue_cleared_on_arrival'])
        self.assertEqual(r_1km_q1['fuel_saved_per_cycle_liters'], r_1km_q10['fuel_saved_per_cycle_liters'])

        # Case C: Queued haul with sufficient distance to clear queue yields stop+idle credit, still no unverified INR/CO2
        r_queued = calculate_eco_speed_profile('SH001', 'KOM_980E', 3.5, current_queue_trucks=3)
        self.assertLess(r_queued['eco_speed_kmh'], r_queued['nominal_speed_kmh'])
        self.assertGreater(r_queued['fuel_saved_per_cycle_liters'], 0.5)
        self.assertLessEqual(r_queued['avoided_idle_wait_mins'], r_queued['added_travel_mins'] + 1e-6)
        self.assertIsNone(r_queued['shift_inr_saved'])
        self.assertIsNone(r_queued['shift_co2_avoided_kg'])
        self.assertEqual(r_queued['economic_benefits_status'], 'DISABLED_PENDING_SITE_RECONCILIATION')

    def test_stage4_api_endpoints(self):
        """Stage 4: Verify REST APIs for health derate, shovel breakdown, and eco-speed."""
        # 1. Health Derate API
        res1 = self.client.post(
            reverse('api_dispatch_health_derate'),
            data=json.dumps({'truck_key': 'KOM_980E', 'defect_stage': 'Moderate Pitting', 'elevation_lift_m': 30.0}),
            content_type='application/json'
        )
        self.assertEqual(res1.status_code, 200)
        self.assertTrue(res1.json()['success'])
        self.assertEqual(res1.json()['result']['derate_pct'], 20.0)

        # 2. Shovel Breakdown API
        res2 = self.client.post(
            reverse('api_dispatch_shovel_breakdown'),
            data=json.dumps({'shovel_id': 'SH002', 'total_fleet_trucks': 18}),
            content_type='application/json'
        )
        self.assertEqual(res2.status_code, 200)
        self.assertTrue(res2.json()['success'])
        self.assertEqual(res2.json()['result']['failed_shovel_id'], 'SH002')

        # 3. Eco-Speed API
        res3 = self.client.post(
            reverse('api_dispatch_eco_speed'),
            data=json.dumps({'shovel_id': 'SH001', 'current_queue_trucks': 2}),
            content_type='application/json'
        )
        self.assertEqual(res3.status_code, 200)
        self.assertTrue(res3.json()['success'])
        self.assertGreater(res3.json()['result']['fuel_saved_per_cycle_liters'], 0.0)
