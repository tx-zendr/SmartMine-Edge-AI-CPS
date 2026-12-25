import os
from django.core.management.base import BaseCommand
from django.contrib.auth.models import User
from apps.accounts.models import UserProfile
from apps.workorders.models import WorkOrder
from apps.pm.models import PMInferenceRecord, CentrifugeStreamEvent
from apps.energy.models import FuelSimulationRecord
from apps.resource_opt.models import DispatchSimulationRecord

class Command(BaseCommand):
    help = 'Seeds initial sample operational data, dev accounts, and telemetry records for local testing.'

    def handle(self, *args, **options):
        admin_pw = os.environ.get('SMARTMINE_SEED_ADMIN_PASSWORD', '').strip()
        tech_pw = os.environ.get('SMARTMINE_SEED_TECH_PASSWORD', '').strip()

        # 1. Local Demo Superuser & Technician (set SMARTMINE_SEED_* passwords or leave unusable)
        if not User.objects.filter(username='ops_admin').exists():
            admin = User.objects.create_superuser('ops_admin', 'ops_admin@example.invalid', admin_pw or None)
            admin.first_name = 'Operations'
            admin.last_name = 'Lead'
            if not admin_pw:
                admin.set_unusable_password()
            admin.save()
            profile, _ = UserProfile.objects.get_or_create(user=admin)
            profile.role = 'CHIEF_ENGINEER'
            profile.badge_number = 'SM-ENG-001'
            profile.save()
            self.stdout.write(self.style.SUCCESS("Created sample user: ops_admin"))
        else:
            admin = User.objects.get(username='ops_admin')

        tech_user, created = User.objects.get_or_create(
            username='maint_tech',
            defaults={'email': 'maint_tech@example.invalid', 'first_name': 'Maintenance', 'last_name': 'Technician'},
        )
        if created:
            if tech_pw:
                tech_user.set_password(tech_pw)
            else:
                tech_user.set_unusable_password()
            tech_user.save()
            p, _ = UserProfile.objects.get_or_create(user=tech_user)
            p.role = 'MAINTENANCE_TECH'
            p.badge_number = 'SM-MNT-042'
            p.save()

        # 2. Seed Work Orders
        if WorkOrder.objects.count() == 0:
            WorkOrder.objects.create(
                title='Nitrogen Pre-Charge Overhaul for Drill Rig 7',
                asset_id='Epiroc Rig - Ind 7',
                asset_type='ROCK_DRILL',
                subsystem='High-Pressure Supply Line Accumulator',
                priority='CRITICAL',
                status='OPEN',
                fault_code='Class 10: C_LowChargeHPAccum',
                confidence=0.9984,
                assigned_to=tech_user,
                created_by=admin,
                description='High-frequency acoustic shock wave energy detected (pin_band_10_25k = 0.319). Diaphragm pre-charge loss in HP circuit.',
                action_plan='Halt drilling immediately. Connect charging manifold to accumulator N2 valve and restore pre-charge to 110 bar nominal.'
            )

            WorkOrder.objects.create(
                title='Damper Hydraulic Seal Overhaul on Validation Rig 8',
                asset_id='Epiroc Rig - Ind 8',
                asset_type='ROCK_DRILL',
                subsystem='Damper Hydraulic Chamber Seals',
                priority='WARNING',
                status='IN_PROGRESS',
                fault_code='Class 3: B_BSealMissing',
                confidence=0.9421,
                assigned_to=tech_user,
                created_by=admin,
                description='Elevated cushion pulsation detected in damper chamber (pdmp_ptp = 7.666). Internal seal bypass indicated.',
                action_plan='Disassemble damper front head during next shift break. Replace inner B-seal kit and check cylinder bore for scoring.'
            )

            WorkOrder.objects.create(
                title='Centrifuge CFG-42 Solid Bearing Thermal Inspection',
                asset_id='CFG-42 Centrifuge',
                asset_type='CENTRIFUGE',
                subsystem='Solids Discharge Roller Bearings',
                priority='WARNING',
                status='OPEN',
                fault_code='CENTRIFUGE_ANOMALY',
                confidence=0.9150,
                assigned_to=tech_user,
                created_by=admin,
                description='Bearing temperature excursion above Huber equilibrium baseline (TempSolid = 72.8 °C vs expected 66.4 °C).',
                action_plan='Inspect automatic grease lubrication injector pressure. Verify centrifuge wash cycle cycle times to eliminate cake buildup.'
            )

            WorkOrder.objects.create(
                title='Electric Motor M-04 Weibull Grease Renewal',
                asset_id='Motor Unit M-04',
                asset_type='MOTOR',
                subsystem='Drive End Spherical Roller Bearing',
                priority='ADVISORY',
                status='RESOLVED',
                fault_code='WEIBULL_RELIABILITY_TRIGGER',
                confidence=0.8850,
                assigned_to=tech_user,
                created_by=admin,
                description='Weibull cumulative hazard parameter beta=2.1, operating hours reached eta=4200h window.',
                action_plan='Perform acoustic ultrasound greasing until high-frequency decibels drop to nominal baseline.',
                resolution_notes='Ultrasound greasing completed. Vibration RMS dropped from 2.8 mm/s to 1.1 mm/s. Tested nominal under full load.'
            )
            self.stdout.write(self.style.SUCCESS("Seeded 4 realistic operational work orders."))

        # 3. Seed PM Inference Records
        if PMInferenceRecord.objects.count() == 0:
            PMInferenceRecord.objects.create(
                cycle_id='STRIKE-IND7-00120',
                machine_individual='Validation Unit 7',
                predicted_class_id=10,
                predicted_label='High-Pressure Accumulator Nitrogen Pre-Charge Loss',
                confidence=0.9984,
                alert_level='Critical',
                subsystem='HP Supply Accumulator',
                top_xai=[
                    {'feature': 'pin_band_10_25k', 'impact': 14.31, 'channel': 'pin', 'domain': 'Frequency'},
                    {'feature': 'po_median', 'impact': 8.90, 'channel': 'po', 'domain': 'Time'}
                ]
            )
            PMInferenceRecord.objects.create(
                cycle_id='STRIKE-REF3-00042',
                machine_individual='Machine 3 (Reference)',
                predicted_class_id=0,
                predicted_label='Nominal Operating State (No Fault)',
                confidence=0.9794,
                alert_level='Normal',
                subsystem='Percussion Circuit',
                top_xai=[
                    {'feature': 'pin_spec_centroid', 'impact': 6.50, 'channel': 'pin', 'domain': 'Frequency'}
                ]
            )
            self.stdout.write(self.style.SUCCESS("Seeded PM inference records."))

        self.stdout.write(self.style.SUCCESS("SmartMine data seeding completed!"))
