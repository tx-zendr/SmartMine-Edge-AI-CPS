from django.test import TestCase, Client
from django.urls import reverse
from django.contrib.auth.models import User
from apps.workorders.models import WorkOrder

class WorkOrdersTestCase(TestCase):
    def setUp(self):
        self.client = Client()
        self.user = User.objects.create_user(username='tech', password='techpassword123')

    def test_work_order_creation_and_auto_id(self):
        wo = WorkOrder.objects.create(
            title='Check Accumulator Pressure',
            asset_id='Drill Rig 7',
            priority='CRITICAL',
            status='OPEN',
            description='Low charge detected.'
        )
        self.assertTrue(wo.order_id.startswith('WO-'))
        self.assertIn(str(wo.created_at.year), wo.order_id)

    def test_work_order_crud_views(self):
        # 1. Create via view
        res = self.client.post(reverse('workorder_create'), {
            'title': 'Test Seal Inspection',
            'asset_id': 'Drill Rig 8',
            'asset_type': 'ROCK_DRILL',
            'subsystem': 'Damper',
            'priority': 'WARNING',
            'status': 'OPEN',
            'fault_code': 'B_SEAL',
            'confidence': 0.95,
            'description': 'Test inspection order description.'
        })
        self.assertEqual(res.status_code, 302)
        self.assertEqual(WorkOrder.objects.count(), 1)
        wo = WorkOrder.objects.first()

        # 2. Detail view
        res_detail = self.client.get(reverse('workorder_detail', kwargs={'pk': wo.pk}))
        self.assertEqual(res_detail.status_code, 200)
        self.assertContains(res_detail, 'Test Seal Inspection')

        # 3. Update view
        res_update = self.client.post(reverse('workorder_update', kwargs={'pk': wo.pk}), {
            'title': 'Test Seal Inspection Updated',
            'asset_id': 'Drill Rig 8',
            'asset_type': 'ROCK_DRILL',
            'subsystem': 'Damper',
            'priority': 'WARNING',
            'status': 'RESOLVED',
            'description': 'Updated test description.',
            'resolution_notes': 'Repaired damper seal.'
        })
        self.assertEqual(res_update.status_code, 302)
        wo.refresh_from_db()
        self.assertEqual(wo.status, 'RESOLVED')
        self.assertIsNotNone(wo.resolved_at)

        # 4. Delete view
        res_delete = self.client.post(reverse('workorder_delete', kwargs={'pk': wo.pk}))
        self.assertEqual(res_delete.status_code, 302)
        self.assertEqual(WorkOrder.objects.count(), 0)
