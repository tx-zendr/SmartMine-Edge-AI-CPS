from django.test import TestCase, Client
from django.urls import reverse
from apps.workorders.models import WorkOrder

class CoreViewsTestCase(TestCase):
    def setUp(self):
        self.client = Client()

    def test_dashboard_status_code(self):
        response = self.client.get(reverse('home'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'SmartMine')
        self.assertContains(response, '34,045')
        self.assertContains(response, '0.8602')
        self.assertContains(response, 'Pooled OOF macro F1')
        self.assertContains(response, 'DATASET REPLAY')
        self.assertNotContains(response, 'True DAQ')

    def test_cps_architecture_status_code(self):
        response = self.client.get(reverse('cps_architecture'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, '50 kHz')
        self.assertContains(response, '54')

    def test_reports_explorer_status_code(self):
        response = self.client.get(reverse('reports_explorer'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Technical Specifications')
