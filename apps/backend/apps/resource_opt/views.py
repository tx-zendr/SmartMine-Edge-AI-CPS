from django.shortcuts import render
from django.views import View
from django.contrib import messages
from apps.resource_opt.services import (
    calculate_dispatch_assignment,
    calculate_health_aware_dispatch,
    handle_shovel_breakdown_event,
    calculate_eco_speed_profile,
    SHOVEL_CATALOG,
    TRUCK_CATALOG,
    BEFORE_AFTER_STATS
)
from apps.resource_opt.models import DispatchSimulationRecord

class ResourceDashboardView(View):
    template_name = 'resource/dashboard.html'

    def get(self, request):
        # Default scenario: P&H 4100XPC with Komatsu 980E
        result = calculate_dispatch_assignment(
            shovel_id='SH001',
            truck_model_key='KOM_980E',
            haul_distance_km=3.5,
            current_queue_trucks=1
        )

        recent_dispatches = DispatchSimulationRecord.objects.all()[:5]

        health_derate = calculate_health_aware_dispatch(
            truck_id='TRK-104',
            truck_model_key='KOM_980E',
            shovel_id='SH001',
            haul_distance_km=3.5,
            elevation_lift_m=85.0,
            defect_stage='Incipient Pitting',
            health_index=0.82
        )
        eco_speed = calculate_eco_speed_profile(
            shovel_id='SH001',
            truck_model_key='KOM_980E',
            haul_distance_km=3.5,
            current_queue_trucks=2
        )

        context = {
            'result': result,
            'health_derate': health_derate,
            'eco_speed': eco_speed,
            'shovels': SHOVEL_CATALOG,
            'trucks': TRUCK_CATALOG,
            'before_after': BEFORE_AFTER_STATS,
            'recent_dispatches': recent_dispatches,
        }
        return render(request, self.template_name, context)

    def post(self, request):
        try:
            shovel_id = request.POST.get('shovel_id', 'SH001')
            truck_key = request.POST.get('truck_key', 'KOM_980E')
            distance = float(request.POST.get('haul_distance_km', 3.5))
            queue = int(request.POST.get('current_queue_trucks', 1))
        except ValueError:
            shovel_id, truck_key, distance, queue = 'SH001', 'KOM_980E', 3.5, 1

        result = calculate_dispatch_assignment(
            shovel_id=shovel_id,
            truck_model_key=truck_key,
            haul_distance_km=distance,
            current_queue_trucks=queue
        )

        # Save record
        DispatchSimulationRecord.objects.create(
            shovel_id=result['shovel_name'],
            truck_model=result['truck_name'],
            pit_bench=result['bench'],
            payload_tons=result['payload_tons'],
            haul_distance_km=distance,
            current_queue_trucks=queue,
            spot_time_mins=result['spot_time_mins'],
            load_time_mins=result['load_time_mins'],
            haul_time_mins=result['haul_time_mins'],
            dump_time_mins=result['dump_time_mins'],
            empty_return_time_mins=result['empty_return_mins'],
            total_cycle_mins=result['total_cycle_mins'],
            match_factor=result['match_factor'],
            dispatch_status=result['status'],
            recommendation=result['recommendation']
        )

        messages.success(request, f"Dispatch evaluated: {result['status']} (Match Factor: {result['match_factor']})")

        recent_dispatches = DispatchSimulationRecord.objects.all()[:5]

        health_derate = calculate_health_aware_dispatch(
            truck_id='TRK-104',
            truck_model_key=truck_key,
            shovel_id=shovel_id,
            haul_distance_km=distance,
            elevation_lift_m=85.0,
            defect_stage='Incipient Pitting',
            health_index=0.82
        )
        eco_speed = calculate_eco_speed_profile(
            shovel_id=shovel_id,
            truck_model_key=truck_key,
            haul_distance_km=distance,
            current_queue_trucks=queue
        )

        context = {
            'result': result,
            'health_derate': health_derate,
            'eco_speed': eco_speed,
            'shovels': SHOVEL_CATALOG,
            'trucks': TRUCK_CATALOG,
            'before_after': BEFORE_AFTER_STATS,
            'recent_dispatches': recent_dispatches,
            'form_data': {
                'shovel_id': shovel_id,
                'truck_key': truck_key,
                'haul_distance_km': distance,
                'current_queue_trucks': queue
            }
        }
        return render(request, self.template_name, context)
