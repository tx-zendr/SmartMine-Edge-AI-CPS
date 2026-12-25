import json
from datetime import datetime, timezone
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.utils.decorators import method_decorator
from django.views import View
from apps.pm.services import classify_rock_drill_cycle
from apps.pm.centrifuge_service import run_streaming_step
from apps.pm.vibration_service import get_vibration_engine, classify_motor_vibration
from apps.pm.prognostics_service import get_vibration_tracker
from apps.energy.services import calculate_fuel_consumption
from apps.resource_opt.services import (
    calculate_dispatch_assignment,
    solve_dispatch_optimization,
    calculate_health_aware_dispatch,
    handle_shovel_breakdown_event,
    calculate_eco_speed_profile
)
from apps.workorders.models import WorkOrder
from apps.pm.simulator import get_simulator, SIMULATED_MACHINES
from apps.pm.telemetry_pipeline import get_telemetry_pipeline
from apps.pm.validator import get_validation_suite
from apps.pm.dataset_streamer import dataset_streamer

def _is_finite_number(val) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return float(val) == float(val) and abs(float(val)) != float('inf')


def health_check_api(request):
    """API liveness/readiness check verifying database connectivity and ML model availability."""
    components = {
        'database': False,
        'rock_drill_model': False,
        'vibration_model': False,
        'energy_model': False,
    }
    open_work_orders = None
    try:
        open_work_orders = WorkOrder.objects.filter(status__in=['OPEN', 'IN_PROGRESS']).count()
        components['database'] = True
    except Exception:
        components['database'] = False

    try:
        from apps.pm.services import get_lightgbm_model
        components['rock_drill_model'] = get_lightgbm_model() is not None
    except Exception:
        components['rock_drill_model'] = False

    try:
        engine = get_vibration_engine()
        components['vibration_model'] = engine is not None
    except Exception:
        components['vibration_model'] = False

    try:
        from apps.energy.services import get_energy_model
        components['energy_model'] = get_energy_model() is not None
    except Exception:
        components['energy_model'] = False

    all_ready = all(components.values())
    pipeline_stats = get_telemetry_pipeline().get_pipeline_stats()
    return JsonResponse({
        'status': 'OPERATIONAL' if all_ready else 'DEGRADED',
        'system': 'SmartMine Edge AI-CPS',
        'version': 'v2.4-Edge',
        'inference_engine': 'LightGBM Native C++ & Huber Causal Pipeline',
        'components': components,
        'pipeline_stats': pipeline_stats,
        'sampling_daq_khz': None,
        'required_drill_sampling_khz': 50,
        'open_work_orders': open_work_orders
    }, status=200 if all_ready else 503)

@method_decorator(csrf_exempt, name='dispatch')
class PredictRockDrillApi(View):
    def post(self, request):
        try:
            data = json.loads(request.body.decode('utf-8'))
        except Exception:
            return JsonResponse({'error': 'Invalid JSON body'}, status=400)

        if not isinstance(data, dict) or not isinstance(data.get('features'), dict):
            return JsonResponse({'error': 'Expected feature object'}, status=400)
        features = data['features']
        machine_id = data.get('machine_id', 'Edge Rock Drill Rig 7')

        try:
            result = classify_rock_drill_cycle(features, machine_id=machine_id)
        except (KeyError, TypeError, ValueError, OverflowError):
            return JsonResponse({"error": "Expected 54 finite drill features"}, status=422)
        except RuntimeError:
            return JsonResponse({"error": "Model unavailable"}, status=503)
        return JsonResponse({'success': True, 'result': result})

@method_decorator(csrf_exempt, name='dispatch')
class StreamCentrifugeApi(View):
    def post(self, request):
        try:
            data = json.loads(request.body.decode('utf-8'))
        except Exception:
            return JsonResponse({'error': 'Invalid JSON body'}, status=400)

        if not isinstance(data, dict):
            return JsonResponse({'error': 'Expected JSON object'}, status=400)
        try:
            raw_vals = [data.get('torque', 70.0), data.get('vibration', 0.65), data.get('temp_solid', 65.0), data.get('temp_liquid', 60.5)]
            if any(isinstance(v, bool) for v in raw_vals):
                return JsonResponse({'error': 'Boolean values are not permitted'}, status=400)
            torque, vibration, temp_solid, temp_liquid = [float(v) for v in raw_vals]
            if not all(_is_finite_number(v) for v in (torque, vibration, temp_solid, temp_liquid)):
                return JsonResponse({'error': 'Non-finite centrifuge sensor parameters'}, status=400)
        except (TypeError, ValueError, OverflowError):
            return JsonResponse({'error': 'Invalid numeric centrifuge parameters'}, status=400)

        output = run_streaming_step(torque, vibration, temp_solid, temp_liquid)
        if output.get('status') == 'REJECTED':
            return JsonResponse({'success': False, 'error': output.get('error', 'Rejected centrifuge reading'), 'output': output}, status=422)
        return JsonResponse({'success': True, 'output': output})

@method_decorator(csrf_exempt, name='dispatch')
class PredictVibrationApi(View):
    """
    IEEE PHM 2023 Vibration Diagnostic API (Phase 4 Refactored).
    Outputs operational diagnostic defect stages (Healthy, Incipient Pitting, Moderate Pitting, Severe Spalling)
    and maintenance recommendations, de-linked from synthetic continuous RUL.
    """
    def post(self, request):
        try:
            data = json.loads(request.body.decode('utf-8')) if request.body else {}
        except Exception:
            return JsonResponse({'error': 'Invalid JSON body'}, status=400)

        if not isinstance(data, dict):
            return JsonResponse({'error': 'Expected JSON object'}, status=400)
        features = data.get('features', data)
        if not isinstance(features, dict):
            return JsonResponse({'error': 'Expected feature object'}, status=400)
        asset_id = data.get('asset_id', 'CONVEYOR_MOTOR_01')

        try:
            engine = get_vibration_engine()
            res = engine.predict_sample(features, asset_id=asset_id, include_xai=True)
            return JsonResponse({'success': True, 'assessment': res})
        except RuntimeError as e:
            return JsonResponse({'success': False, 'error': str(e)}, status=503)
        except Exception as e:
            return JsonResponse({'success': False, 'error': str(e)}, status=400)

@method_decorator(csrf_exempt, name='dispatch')
class VibrationPrognosticsApi(View):
    """
    Phase 5: Continuous Vibration Degradation & Prognostics Trajectory API.
    Provides sequential health index tracking, exponential wear rate, and 95% confidence RUL bounds.
    """
    def get(self, request):
        asset_id = request.GET.get('asset_id', 'CONVEYOR_MOTOR_01')
        tracker = get_vibration_tracker(asset_id)
        rul_info = tracker.compute_prognostic_rul()
        history = tracker.get_trajectory_history(limit=50)
        return JsonResponse({
            'success': True,
            'asset_id': asset_id,
            'prognostics': rul_info,
            'history': history,
            'history_count': len(history)
        })

    def post(self, request):
        try:
            data = json.loads(request.body.decode('utf-8')) if request.body else {}
        except Exception:
            return JsonResponse({'error': 'Invalid JSON body'}, status=400)

        asset_id = data.get('asset_id', 'CONVEYOR_MOTOR_01')
        tracker = get_vibration_tracker(asset_id)

        # Allow recording custom observation point
        if 'operating_hours' in data and 'health_index' in data:
            tracker.record_observation(
                operating_hours=float(data['operating_hours']),
                p_risk=float(data.get('p_risk', 0.1)),
                severity_score=float(data.get('severity_score', 1.0)),
                health_index=float(data['health_index']),
                defect_stage=str(data.get('defect_stage', 'Incipient Pitting')),
                vibration_rms=float(data.get('vibration_rms', 1.2))
            )

        rul_info = tracker.compute_prognostic_rul()
        history = tracker.get_trajectory_history(limit=50)
        return JsonResponse({
            'success': True,
            'asset_id': asset_id,
            'prognostics': rul_info,
            'history': history
        })

@method_decorator(csrf_exempt, name='dispatch')
class CalculateFuelApi(View):
    def post(self, request):
        try:
            data = json.loads(request.body.decode('utf-8'))
        except Exception:
            return JsonResponse({'error': 'Invalid JSON body'}, status=400)

        if not isinstance(data, dict):
            return JsonResponse({"error": "Expected object"}, status=400)
        try:
            truck_model = data.get('truck_model', 'RTH136')
            raw_nums = [
                data.get('payload_tons', 136.0),
                data.get('haul_distance_km', 4.5),
                data.get('elevation_lift_m', 85.0),
                data.get('road_quality_index', 3),
            ]
            if any(isinstance(v, bool) for v in raw_nums):
                return JsonResponse({"error": "Boolean values are not permitted"}, status=400)
            payload = float(raw_nums[0])
            dist = float(raw_nums[1])
            elevation = float(raw_nums[2])
            rqi = int(raw_nums[3])
            if not all(_is_finite_number(v) for v in (payload, dist, elevation)):
                return JsonResponse({"error": "Non-finite fuel scenario inputs"}, status=400)

            result = calculate_fuel_consumption(truck_model, payload, dist, elevation, rqi, data.get("shift_name", "Day Shift"))
        except RuntimeError:
            from django.http import HttpResponse
            return HttpResponse("Energy prediction unavailable", status=503)
        except (ValueError, TypeError, OverflowError):
            return JsonResponse({"error": "Invalid fuel scenario"}, status=400)
        return JsonResponse({'success': True, 'result': result})

@method_decorator(csrf_exempt, name='dispatch')
class DispatchRecommendApi(View):
    def post(self, request):
        try:
            data = json.loads(request.body.decode('utf-8'))
        except Exception:
            return JsonResponse({'error': 'Invalid JSON body'}, status=400)

        action = str(data.get('action', '')).upper()
        if action == 'OPTIMIZE':
            circuits = data.get('circuits')
            fleet = int(data.get('total_fleet_trucks', 19))
            truck_key = data.get('truck_key', 'KOM_980E')
            result = solve_dispatch_optimization(circuits_data=circuits, total_fleet_trucks=fleet, truck_model_key=truck_key)
            return JsonResponse({'success': True, 'result': result})

        shovel_id = data.get('shovel_id', 'SH001')
        truck_key = data.get('truck_key', 'KOM_980E')
        dist = float(data.get('haul_distance_km', 3.5))
        queue = int(data.get('current_queue_trucks', 1))

        result = calculate_dispatch_assignment(shovel_id, truck_key, dist, queue)
        return JsonResponse({'success': True, 'result': result})


@method_decorator(csrf_exempt, name='dispatch')
class DispatchOptimizeApi(View):
    """
    Mathematical LP Dispatch Optimization Endpoint.
    POST /api/dispatch/optimize/
    Solves linear programming model using SciPy HiGHS to find optimal truck allocations.
    """
    def post(self, request):
        try:
            data = json.loads(request.body.decode('utf-8')) if request.body else {}
        except Exception:
            data = {}

        circuits = data.get('circuits')
        fleet = int(data.get('total_fleet_trucks', 19))
        truck_key = data.get('truck_key', 'KOM_980E')

        result = solve_dispatch_optimization(
            circuits_data=circuits,
            total_fleet_trucks=fleet,
            truck_model_key=truck_key
        )
        return JsonResponse({'success': True, 'result': result})

    def get(self, request):
        result = solve_dispatch_optimization()
        return JsonResponse({'success': True, 'result': result})

@method_decorator(csrf_exempt, name='dispatch')
class DispatchHealthDerateApi(View):
    """
    Stage 4 (IMP-001): Machine Health-Condition Dynamic Fleet Derating API.
    Dynamically adjusts payload and filters out steep ramp routes when truck wear is detected.
    """
    def post(self, request):
        try:
            data = json.loads(request.body.decode('utf-8')) if request.body else {}
        except Exception:
            return JsonResponse({'error': 'Invalid JSON body'}, status=400)

        if not isinstance(data, dict):
            return JsonResponse({'error': 'Expected JSON object'}, status=400)
        try:
            truck_id = data.get('truck_id', 'TRK-104')
            truck_key = data.get('truck_key', 'KOM_980E')
            shovel_id = data.get('shovel_id', 'SH001')
            dist = float(data.get('haul_distance_km', 3.5))
            elevation = float(data.get('elevation_lift_m', 85.0))
            defect_stage = data.get('defect_stage', 'UNASSESSED')
            hi_raw = data.get('health_index')
            health_index = None if hi_raw is None else float(hi_raw)
            queue = int(data.get('current_queue_trucks', 1))

            res = calculate_health_aware_dispatch(
                truck_id=truck_id,
                truck_model_key=truck_key,
                shovel_id=shovel_id,
                haul_distance_km=dist,
                elevation_lift_m=elevation,
                defect_stage=defect_stage,
                health_index=health_index,
                current_queue_trucks=queue
            )
        except (TypeError, ValueError, OverflowError) as e:
            return JsonResponse({'error': str(e)}, status=400)
        return JsonResponse({'success': True, 'result': res})


@method_decorator(csrf_exempt, name='dispatch')
class DispatchShovelBreakdownApi(View):
    """
    Stage 4 (IMP-002): Event-Triggered Dynamic Shovel Rescheduling API.
    Instantly grounds tripped shovel and re-optimizes en-route haulers via SciPy HiGHS LP.
    """
    def post(self, request):
        try:
            data = json.loads(request.body.decode('utf-8')) if request.body else {}
        except Exception:
            return JsonResponse({'error': 'Invalid JSON body'}, status=400)

        if not isinstance(data, dict):
            return JsonResponse({'error': 'Expected JSON object'}, status=400)
        try:
            shovel_id = data.get('shovel_id', 'SH001')
            reason = data.get('reason', 'Electric Motor Stator Flashover / Bearing Seizure')
            circuits = data.get('circuits')
            fleet = int(data.get('total_fleet_trucks', 19))
            truck_key = data.get('truck_key', 'KOM_980E')
            quality_flag = str(data.get('quality', 'VALID')).upper()
            auto_wo = bool(data.get('auto_create_work_order', True)) and quality_flag not in ('UNASSESSED', 'UNAVAILABLE')

            res = handle_shovel_breakdown_event(
                failed_shovel_id=shovel_id,
                reason=reason,
                circuits_data=circuits,
                total_fleet_trucks=fleet,
                truck_model_key=truck_key,
                auto_create_work_order=auto_wo
            )
        except (TypeError, ValueError, OverflowError) as e:
            return JsonResponse({'error': str(e)}, status=400)
        return JsonResponse({'success': True, 'result': res})


@method_decorator(csrf_exempt, name='dispatch')
class DispatchEcoSpeedApi(View):
    """
    Stage 4 (Item 4.3): Eco-Speed Advisory Profiling API.
    Calculates fuel-optimal cruising speed to glide into shovel loading spot without queue idling.
    """
    def post(self, request):
        try:
            data = json.loads(request.body.decode('utf-8')) if request.body else {}
        except Exception:
            return JsonResponse({'error': 'Invalid JSON body'}, status=400)

        if not isinstance(data, dict):
            return JsonResponse({'error': 'Expected JSON object'}, status=400)
        try:
            shovel_id = data.get('shovel_id', 'SH001')
            truck_key = data.get('truck_key', 'KOM_980E')
            dist = float(data.get('haul_distance_km', 3.5))
            queue = int(data.get('current_queue_trucks', 2))

            res = calculate_eco_speed_profile(
                shovel_id=shovel_id,
                truck_model_key=truck_key,
                haul_distance_km=dist,
                current_queue_trucks=queue
            )
        except (TypeError, ValueError, OverflowError) as e:
            return JsonResponse({'error': str(e)}, status=400)
        return JsonResponse({'success': True, 'result': res})

@method_decorator(csrf_exempt, name='dispatch')
class WorkOrderApi(View):
    def get(self, request):
        orders = WorkOrder.objects.all()[:30]
        data = [{
            'order_id': wo.order_id,
            'title': wo.title,
            'asset_id': wo.asset_id,
            'asset_type': wo.asset_type,
            'subsystem': wo.subsystem,
            'priority': wo.priority,
            'status': wo.status,
            'fault_code': wo.fault_code,
            'confidence': wo.confidence,
            'created_at': wo.created_at.isoformat()
        } for wo in orders]
        return JsonResponse({'count': len(data), 'results': data})

    def post(self, request):
        try:
            data = json.loads(request.body.decode('utf-8'))
        except Exception:
            return JsonResponse({'error': 'Invalid JSON body'}, status=400)

        title = data.get('title')
        asset_id = data.get('asset_id')
        if not title or not asset_id:
            return JsonResponse({'error': 'Title and asset_id are required fields.'}, status=400)

        wo = WorkOrder.objects.create(
            title=title,
            asset_id=asset_id,
            asset_type=data.get('asset_type', 'ROCK_DRILL'),
            subsystem=data.get('subsystem', 'General Maintenance'),
            priority=data.get('priority', 'WARNING'),
            status=data.get('status', 'OPEN'),
            fault_code=data.get('fault_code', ''),
            confidence=float(data['confidence']) if data.get('confidence') is not None else 0.0,
            description=data.get('description', 'Auto-generated via REST API.'),
            action_plan=data.get('action_plan', '')
        )
        return JsonResponse({'success': True, 'order_id': wo.order_id, 'id': wo.id}, status=201)

    def patch(self, request):
        try:
            data = json.loads(request.body.decode('utf-8'))
        except Exception:
            return JsonResponse({'error': 'Invalid JSON body'}, status=400)

        order_id = data.get('order_id')
        wo_id = data.get('id')

        try:
            if order_id:
                wo = WorkOrder.objects.get(order_id=order_id)
            elif wo_id:
                wo = WorkOrder.objects.get(id=wo_id)
            else:
                return JsonResponse({'error': 'order_id or id required'}, status=400)
        except WorkOrder.DoesNotExist:
            return JsonResponse({'error': 'Work order not found'}, status=404)

        if 'status' in data:
            new_status = data['status']
            if new_status in dict(WorkOrder.STATUS_CHOICES):
                wo.status = new_status
            else:
                return JsonResponse({'error': f'Invalid status: {new_status}'}, status=400)

        if 'priority' in data and data['priority'] in dict(WorkOrder.PRIORITY_CHOICES):
            wo.priority = data['priority']

        if 'action_plan' in data:
            wo.action_plan = data['action_plan']

        wo.save()
        return JsonResponse({
            'success': True,
            'order_id': wo.order_id,
            'id': wo.id,
            'status': wo.status,
            'status_display': wo.get_status_display()
        })


# =========================================================================
# Virtual Sensor Simulator & Telemetry Ingestion APIs
# =========================================================================

@method_decorator(csrf_exempt, name='dispatch')
class TelemetryIngestApi(View):
    """
    Unified Ingestion API.
    POST /api/telemetry/ingest/ : Validates, cleans, extracts features, runs PM model inference.
    GET /api/telemetry/latest/ : Returns latest reading, history, and rejection metrics.
    """

    def post(self, request):
        if len(request.body) > 2 * 1024 * 1024:
            return JsonResponse({'status': 'REJECTED', 'error': 'Payload exceeds 2 MiB limit'}, status=413)
        try:
            data = json.loads(request.body.decode('utf-8'))
        except Exception:
            return JsonResponse({'status': 'REJECTED', 'error': 'Invalid JSON body in HTTP request'}, status=400)

        pipeline = get_telemetry_pipeline()
        if not isinstance(data, dict):
            return JsonResponse({"status": "REJECTED", "error": "Expected object"}, status=400)
        persist = data.get('persist_db', True)
        if not isinstance(persist, bool):
            return JsonResponse({"status": "REJECTED", "error": "persist_db must be a boolean"}, status=400)
        result = pipeline.process_telemetry(data, persist_db=persist)
        if isinstance(result, dict):
            result['server_source_status'] = 'SIMULATED' if bool(data.get('is_simulated', False)) else 'UNAUTHENTICATED_CLIENT_INGEST'

        status_code = 200
        if result.get('status') == 'REJECTED':
            status_code = 422 # Unprocessable Entity
        elif result.get('status') == 'ERROR':
            status_code = 500

        return JsonResponse(result, status=status_code)

    def get(self, request):
        pipeline = get_telemetry_pipeline()
        latest = pipeline.get_latest_telemetry()
        history = pipeline.get_recent_records(limit=int(request.GET.get('limit', 30)))
        rejections = pipeline.get_rejection_log(limit=15)
        stats = pipeline.get_pipeline_stats()

        return JsonResponse({
            'success': True,
            'latest': latest,
            'history': history,
            'rejections': rejections,
            'stats': stats
        })


@method_decorator(csrf_exempt, name='dispatch')
class SimulatorControlApi(View):
    """
    Virtual Sensor Simulator Control & Status API.
    POST /api/simulator/control/ : Start, Pause, Resume, Stop, Reset, Configure, Inject.
    GET /api/simulator/status/ : Returns live simulator state & active machine parameters.
    """

    def post(self, request):
        try:
            data = json.loads(request.body.decode('utf-8'))
        except Exception:
            return JsonResponse({'error': 'Invalid JSON body'}, status=400)

        sim = get_simulator()
        action = data.get('action', '').upper()

        if action == 'START':
            interval = float(data.get('interval_sec', 1.0))
            res = sim.start(interval_sec=interval)
        elif action == 'PAUSE':
            res = sim.pause()
        elif action == 'RESUME':
            res = sim.resume()
        elif action == 'STOP':
            res = sim.stop()
        elif action == 'RESET':
            res = sim.reset()
        elif action == 'CONFIGURE':
            scenario = data.get('scenario', 'NORMAL')
            custom = data.get('custom_params')
            machine_id = data.get('machine_id')
            if machine_id:
                sim.select_machine(machine_id)
            sim.configure_scenario(scenario, custom)
            res = sim.get_status()
        elif action == 'INJECT':
            dist_type = data.get('disturbance_type', 'ACUTE_SHOCK')
            magnitude = float(data.get('magnitude', 2.0))
            res = sim.inject_disturbance(dist_type, magnitude)
        elif action == 'SELECT_CASE':
            case_id = data.get('case_id', 'TC-01')
            sample = sim.select_test_case(case_id)
            if sample:
                reading = sim.generate_single_reading()
                return JsonResponse({'success': True, 'case_id': case_id, 'reading': reading})
            return JsonResponse({'error': f"Unknown test case '{case_id}'"}, status=404)
        elif action == 'SET_MODE':
            mode = data.get('mode', 'DATASET_STREAM')
            sim.set_data_mode(mode)
            res = sim.get_status()
        elif action == 'SET_RATE':
            interval = float(data.get('interval_sec', 1.0))
            if interval > 0.05:
                sim.interval_sec = interval
            res = sim.get_status()
        elif action == 'STEP':
            # Generate a single reading synchronously
            reading = sim.generate_single_reading()
            return JsonResponse({'success': True, 'reading': reading})
        else:
            return JsonResponse({'error': f"Unknown simulator action '{action}'. Supported: START, PAUSE, RESUME, STOP, RESET, CONFIGURE, INJECT, STEP, SELECT_CASE, SET_MODE, SET_RATE"}, status=400)

        return JsonResponse({'success': True, 'simulator': res})

    def get(self, request):
        sim = get_simulator()
        status = sim.get_status()
        history = sim.get_recent_history(limit=int(request.GET.get('limit', 20)))
        return JsonResponse({
            'success': True,
            'status': status,
            'recent_readings': history,
            'machines_catalog': SIMULATED_MACHINES
        })


@method_decorator(csrf_exempt, name='dispatch')
class ModelValidationApi(View):
    """
    Model Testing & Validation API.
    POST /api/validation/run/ : Execute single test or entire validation suite.
    GET /api/validation/catalog/ : Return test suite catalog and descriptions.
    """

    def post(self, request):
        try:
            data = json.loads(request.body.decode('utf-8'))
        except Exception:
            data = {}

        suite = get_validation_suite()
        test_id = data.get('test_id', 'ALL').upper()

        if test_id == 'ALL':
            results = suite.run_all_tests()
            return JsonResponse({'success': True, 'suite_run': results})
        else:
            single_result = suite.run_test(test_id)
            return JsonResponse({'success': True, 'test_result': single_result})

    def get(self, request):
        suite = get_validation_suite()
        action = request.GET.get('action', 'catalog')
        if action == 'history':
            return JsonResponse({'success': True, 'history': suite.history[-50:]})
        return JsonResponse({'success': True, 'catalog': suite.get_test_catalog()})


@method_decorator(csrf_exempt, name='dispatch')
class FleetTelemetryApi(View):
    """
    Unified Fleet Telemetry API.
    GET /api/telemetry/fleet/
    Independent dataset replay across three machines with isolated state.
    """

    def get(self, request):
        from apps.pm.telemetry_pipeline import TelemetryPipeline
        pipeline = TelemetryPipeline()

        def _dataset_label(sample_dict):
            ds = sample_dict.get('dataset_source') or {}
            if ds.get('source_kind') != 'RECORDED_DATASET':
                return None
            digest = str(ds.get('sha256') or '')[:12]
            return f"{ds.get('file')} (sha256:{digest}, rows={ds.get('total_dataset_rows', 0)})"

        def _process_or_unavailable(machine_id, name, subsystem, m_type, location, sample_dict):
            ds = sample_dict.get('dataset_source') or {}
            if not sample_dict.get('online', False) or ds.get('source_kind') == 'UNAVAILABLE':
                err = ds.get('error', 'Physical dataset unavailable')
                return {
                    'id': machine_id,
                    'name': name,
                    'subsystem': subsystem,
                    'type': m_type,
                    'location': location,
                    'online': False,
                    'status': 'UNAVAILABLE',
                    'sensors': {},
                    'ground_truth': sample_dict.get('ground_truth', {'state': 'UNAVAILABLE'}),
                    'inference': {'status': 'UNAVAILABLE', 'error': err},
                    'transparency': {
                        'predicted_state': 'UNAVAILABLE',
                        'prediction_match': None,
                        'source_kind': 'UNAVAILABLE',
                    },
                    'latency_ms': None,
                    'dataset_source': ds,
                    'dataset_file': None,
                }

            replay_ts = datetime.now(timezone.utc).isoformat()
            res = pipeline.process_telemetry({
                'machine_id': machine_id,
                'timestamp': replay_ts,
                'sensors': sample_dict['sensors'],
                'features': sample_dict.get('features'),
                'ground_truth': sample_dict.get('ground_truth'),
                'dataset_source': ds,
                'is_simulated': True,
            }, persist_db=False)
            ok = (res.get('status') == 'SUCCESS')
            return {
                'id': machine_id,
                'name': name,
                'subsystem': subsystem,
                'type': m_type,
                'location': location,
                'online': ok,
                'status': res.get('transparency', {}).get('predicted_state', 'UNASSESSED') if ok else 'UNAVAILABLE',
                'sensors': res.get('sensors', {}),
                'ground_truth': res.get('ground_truth', {}),
                'inference': res.get('inference', {'status': res.get('status'), 'error': res.get('error')}),
                'transparency': res.get('transparency', {}),
                'latency_ms': res.get('latency_ms') if ok else None,
                'dataset_source': ds,
                'dataset_file': _dataset_label(sample_dict),
            }

        # 1. Epiroc Rock Drill Rig 07
        rd_sample = dataset_streamer.sample_random_cycle('ROCK_DRILL_RIG7')
        # 2. Sulzer CFG-42 Potash Centrifuge
        cfg_sample = dataset_streamer.sample_random_cycle('CFG42_CENTRIFUGE')
        # 3. Siemens SIMOTICS 1LE0 Heavy Industrial Motor (IEEE PHM 2023 Vibration Dataset)
        motor_sample = dataset_streamer.sample_random_cycle('MOTOR_PHM23')

        machines = [
            _process_or_unavailable(
                'ROCK_DRILL_RIG7',
                'Epiroc COP 1838+ Hydraulic Rock Drill',
                'Hydraulic Percussion & Damper Circuit',
                'PERCUSSION_DRILL',
                'Underground Stope 03 (Zone West)',
                rd_sample,
            ),
            _process_or_unavailable(
                'CFG42_CENTRIFUGE',
                'Sulzer CFG-42 Industrial Potash Centrifuge',
                'Planetary Basket & Hydrodynamic Bearings',
                'CENTRIFUGE',
                'Chemical Beneficiation Plant (Train A)',
                cfg_sample,
            ),
            _process_or_unavailable(
                'MOTOR_PHM23',
                'Siemens SIMOTICS 1LE0 Heavy Industrial Motor M-04',
                'Drive Pinion & Planetary Reducer Bearings',
                'ELECTRIC_MOTOR',
                'Primary Jaw Crusher Drive Shed (Zone North)',
                motor_sample,
            ),
        ]

        # Calculate fleet-wide telemetry KPIs strictly from online machines
        online_machines = [m for m in machines if m.get('online')]
        total_online = len(online_machines)
        alerts_count = sum(1 for m in online_machines if m['status'] in ['WARNING', 'CRITICAL', 'HIGH'])
        matches = sum(1 for m in online_machines if m.get('transparency', {}).get('prediction_match') is True)
        match_rate = round((matches / total_online) * 100, 1) if total_online > 0 else None
        latencies = [m['latency_ms'] for m in online_machines if m.get('latency_ms') is not None]
        avg_latency = round(sum(latencies) / len(latencies), 2) if latencies else None

        return JsonResponse({
            'success': True,
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'fleet_summary': {
                'total_online': total_online,
                'total_assets': len(machines),
                'active_alerts': alerts_count,
                'match_rate_pct': match_rate,
                'avg_latency_ms': avg_latency,
                'mode': 'RECORDED_DATASET_REPLAY' if total_online > 0 else 'UNAVAILABLE',
                'source_kind': 'RECORDED_DATASET' if total_online > 0 else 'UNAVAILABLE',
            },
            'machines': machines,
            'cases_catalog': dataset_streamer.get_catalog_of_cases()
        })
