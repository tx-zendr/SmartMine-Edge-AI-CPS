from django.shortcuts import render
from django.views.generic import TemplateView
from apps.workorders.models import WorkOrder
from apps.pm.models import PMInferenceRecord, CentrifugeStreamEvent
from apps.pm.services import get_preset_test_cycles, ROCK_DRILL_CLASSES
from apps.resource_opt.services import BEFORE_AFTER_STATS

class DashboardView(TemplateView):
    template_name = 'core/dashboard.html'

    def get_context_data(self, **kwargs):
        context = super().get_context_data(**kwargs)

        # Real statistics & proposal KPIs
        context['stats'] = {
            'total_rock_drill_cycles': 34045,
            'active_development_units': 5,
            'external_audit_units': 3,
            'total_haul_cycles': 50016 + 28864,
            'fleet_shovels': 11,
            'pm_best_macro_f1': 0.8602,
            'pm_best_model': 'LightGBM (Native C++)',
            'centrifuge_status': 'Offline minute records',
            'open_work_orders': WorkOrder.objects.filter(status__in=['OPEN', 'IN_PROGRESS']).count(),
            'critical_alerts': WorkOrder.objects.filter(priority='CRITICAL', status__in=['OPEN', 'IN_PROGRESS']).count(),
            'lora_gateway_status': 'No verified LoRa connection'
        }

        # Enterprise SCADA & Operations Center Metadata
        context['doc_meta'] = {
            'project_title': 'SmartMine AI-CPS Enterprise™ — Autonomous Machinery & Fleet Telemetry Cloud',
            'student_name': 'SCADA Fleet Supervisor',
            'student_reg': 'SCADA-OP-774',
            'student_program': 'Industrial Edge Operations & Diagnostics',
            'mentor_name': 'Lead Reliability Engineer',
            'mentor_title': 'Principal Systems Architect, Enterprise Mining CPS',
            'institution': 'SmartMine Global Operations Center',
            'location': 'Central Telemetry Control Room (Pit 04 / Underground)',
            'coe': 'Autonomous Mining & Predictive Maintenance Operations',
            'domain': '4S Mining (Safe, Smart, Sustainable, and Scalable Operations)',
            'initiative': 'Production Machinery Health Monitoring & Control'
        }

        # Recent Work Orders
        context['recent_work_orders'] = WorkOrder.objects.all()[:6]

        # Recent Inferences
        context['recent_inferences'] = PMInferenceRecord.objects.all()[:6]

        # Before / After Haulage Summary
        context['haulage_before_after'] = BEFORE_AFTER_STATS

        # Preset cycles for quick test
        context['preset_cycles'] = get_preset_test_cycles()[:4]

        return context



class CPSArchitectureView(TemplateView):
    template_name = 'cps/architecture.html'

    def get_context_data(self, **kwargs):
        context = super().get_context_data(**kwargs)
        context['frozen_metrics'] = {
            'features_count': 54,
            'time_domain_count': 33,
            'freq_domain_count': 21,
            'channels': ['pin (Inlet 50 kHz)', 'pdmp (Damper 50 kHz)', 'po (Return 50 kHz)'],
            'classes_count': 11,
            'cycles_count': 34045,
            'validation': '5-Fold GroupKFold strictly by Machine Individual',
            'leakage_control': 'Development groups disjoint by machine',
            'synthetic_policy': 'Replay and derived health scores must be labeled'
        }
        return context


class ReportsExplorerView(TemplateView):
    template_name = 'reports/explorer.html'

    def get_context_data(self, **kwargs):
        context = super().get_context_data(**kwargs)
        context['module_contracts'] = [
            {
                'name': 'PHM 2022 Hydraulic Rock Drill',
                'target': 'Hydraulic Percussion Drill Rig',
                'records': '34,045 dev cycles (5 individuals)',
                'contract': '54 canonical pressure features @ 50 kHz; 11 classes',
                'status': 'OFFLINE REPLAY ONLY',
            },
            {
                'name': 'Sulzer CFG-42 Centrifuge',
                'target': 'Industrial Potash Centrifuge',
                'records': '525,600 1-min SCADA rows',
                'contract': '4-channel causal streaming residual & persistence monitor',
                'status': 'OFFLINE MINUTE RECORDS',
            },
            {
                'name': 'IEEE PHM 2023 Vibration',
                'target': '45 kW Motor & Helical Gearbox',
                'records': '2,016 dev runs / 800 blind bursts',
                'contract': '73/71 features @ 20.48 kHz; risk screen + severity',
                'status': 'UNLABELED EXTERNAL TEST',
            },
            {
                'name': 'Open-Pit Haulage Dispatch',
                'target': '18-Truck / 3-Shovel Discrete-Event Sim',
                'records': '50,016 Before / 28,864 After cleaned cycles',
                'contract': 'HiGHS LP rate allocation & SimPy/OpenMines replay',
                'status': 'PII WITHHELD / SIMULATED',
            },
            {
                'name': 'Coal Mine Haul Fleet Fuel',
                'target': 'MT96L, RTH136, SKT105E Scenarios',
                'records': '292 shift rows (null-preserving)',
                'contract': 'Observed stratum LightGBM scenario vs heuristic bounds',
                'status': 'NON-CAUSAL SCENARIO ONLY',
            },
        ]
        return context
