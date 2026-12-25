from django.http import HttpResponseBadRequest
from django.shortcuts import render
from django.views import View
from django.contrib import messages
from apps.energy.services import calculate_fuel_consumption, VEHICLE_BASELINES, RQI_MULTIPLIERS
from apps.energy.models import FuelSimulationRecord

class EnergyDashboardView(View):
    template_name = 'energy/dashboard.html'

    def get(self, request):
        # Default scenario: RTH136 hauler on standard haul profile
        model_error = None
        result = None
        try:
            result = calculate_fuel_consumption(
                truck_model='RTH136',
                payload_tons=136.0,
                haul_distance_km=4.8,
                elevation_lift_m=80.0,
                road_quality_index=3,
                shift_name='Day Shift'
            )
        except RuntimeError as exc:
            model_error = str(exc)

        recent_simulations = FuelSimulationRecord.objects.all()[:5]

        context = {
            'result': result,
            'model_error': model_error,
            'vehicles': VEHICLE_BASELINES,
            'rqi_options': RQI_MULTIPLIERS,
            'recent_simulations': recent_simulations,
        }
        return render(request, self.template_name, context, status=503 if model_error else 200)

    def post(self, request):
        try:
            truck_model = request.POST.get('truck_model', 'RTH136')
            payload = float(request.POST.get('payload_tons', 136.0))
            distance = float(request.POST.get('haul_distance_km', 4.8))
            elevation = float(request.POST.get('elevation_lift_m', 80.0))
            rqi = int(request.POST.get('road_quality_index', 3))
            shift_name = request.POST.get('shift_name', 'Day Shift')
            result = calculate_fuel_consumption(truck_model, payload, distance, elevation, rqi, shift_name)
        except RuntimeError:
            from django.http import HttpResponse
            return HttpResponse("Energy prediction unavailable", status=503)
        except (ValueError, TypeError, OverflowError):
            return HttpResponseBadRequest("Invalid fuel scenario")

        # Save record
        FuelSimulationRecord.objects.create(
            truck_model=truck_model,
            payload_tons=payload,
            haul_distance_km=distance,
            elevation_lift_m=elevation,
            road_quality_index=rqi,
            shift_name=shift_name,
            predicted_consumption_l_per_kmt=result['sfc'],
            total_fuel_liters=result['total_fuel_liters'],
            baseline_comparison_delta=result['fuel_delta_pct'],
            estimated_co2_kg=result['co2_kg']
        )

        messages.success(request, f"Energy profile calculated for {truck_model}: {result['total_fuel_liters']} Liters ({result['sfc']} L/(km·t))")

        recent_simulations = FuelSimulationRecord.objects.all()[:5]

        context = {
            'result': result,
            'vehicles': VEHICLE_BASELINES,
            'rqi_options': RQI_MULTIPLIERS,
            'recent_simulations': recent_simulations,
            'form_data': {
                'truck_model': truck_model,
                'payload_tons': payload,
                'haul_distance_km': distance,
                'elevation_lift_m': elevation,
                'road_quality_index': rqi,
                'shift_name': shift_name
            }
        }
        return render(request, self.template_name, context)
