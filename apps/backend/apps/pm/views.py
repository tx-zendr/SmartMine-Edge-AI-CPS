from django.shortcuts import render, redirect
from django.views import View
from django.contrib import messages
from apps.pm.services import (
    classify_rock_drill_cycle,
    get_preset_test_cycles,
    get_pm_benchmark_data,
    ROCK_DRILL_CLASSES,
    CANONICAL_54_FEATURES,
    TOP_XAI_FEATURES_METADATA
)
from apps.pm.centrifuge_service import (
    run_streaming_step,
    get_candidate_anomalies,
    get_centrifuge_sensor_stats
)
from apps.pm.vibration_service import get_vibration_cbm_summary
from apps.pm.models import PMInferenceRecord, CentrifugeStreamEvent
from apps.pm.simulator import get_simulator, SIMULATED_MACHINES
from apps.pm.telemetry_pipeline import get_telemetry_pipeline
from apps.pm.validator import get_validation_suite

class RockDrillClassifierView(View):
    template_name = 'pm/rock_drill.html'

    def get(self, request):
        presets = get_preset_test_cycles()
        benchmark = get_pm_benchmark_data()

        # Check if a preset is requested via query param
        selected_preset_id = request.GET.get('preset')
        selected_cycle = presets[0]
        if selected_preset_id:
            for p in presets:
                if p['id'] == selected_preset_id:
                    selected_cycle = p
                    break

        # Default prediction on initial load (fail visibly if model unavailable)
        model_error = None
        initial_prediction = None
        try:
            initial_prediction = classify_rock_drill_cycle(
                selected_cycle['features'],
                machine_id=selected_cycle.get('machine', 'Validation Unit 7')
            )
        except RuntimeError as exc:
            model_error = str(exc)

        context = {
            'presets': presets,
            'selected_cycle': selected_cycle,
            'prediction': initial_prediction,
            'model_error': model_error,
            'benchmark_models': benchmark.get('models', []),
            'classes_catalog': ROCK_DRILL_CLASSES,
            'top_xai_anchors': TOP_XAI_FEATURES_METADATA,
        }
        return render(request, self.template_name, context, status=503 if model_error else 200)

    def post(self, request):
        presets = get_preset_test_cycles()
        benchmark = get_pm_benchmark_data()

        selected_preset_id = request.POST.get('preset_id')
        machine_id = request.POST.get('machine_id', 'Recorded Replay Input (Rig 7 Archive)')

        import math
        from django.http import HttpResponseBadRequest

        # Load features from preset or form fields
        feature_dict = {}
        target_preset = None
        if selected_preset_id:
            for p in presets:
                if p['id'] == selected_preset_id:
                    target_preset = p
                    feature_dict = p['features'].copy()
                    break
            if target_preset is None:
                return HttpResponseBadRequest(f"Unknown preset_id: {selected_preset_id}")

        # Override with custom inputs if provided; reject invalid or non-finite values explicitly
        for f in CANONICAL_54_FEATURES:
            if f in request.POST and request.POST[f].strip() != '':
                try:
                    val = float(request.POST[f])
                except (TypeError, ValueError):
                    return HttpResponseBadRequest(f"Invalid numeric value for feature '{f}'")
                if not math.isfinite(val):
                    return HttpResponseBadRequest(f"Non-finite numeric value for feature '{f}'")
                feature_dict[f] = val

        if not feature_dict:
            return HttpResponseBadRequest("Missing preset_id or feature vector for classification")

        from django.http import HttpResponseBadRequest
        try:
            prediction = classify_rock_drill_cycle(feature_dict, machine_id=machine_id)
        except (KeyError, ValueError, OverflowError):
            return HttpResponseBadRequest("Incomplete or invalid pressure features")
        except RuntimeError as exc:
            return render(
                request,
                self.template_name,
                {
                    'presets': presets,
                    'selected_cycle': target_preset or presets[0],
                    'prediction': None,
                    'model_error': str(exc),
                    'benchmark_models': benchmark.get('models', []),
                    'classes_catalog': ROCK_DRILL_CLASSES,
                    'top_xai_anchors': TOP_XAI_FEATURES_METADATA,
                },
                status=503,
            )

        # Log inference to database
        record = PMInferenceRecord.objects.create(
            cycle_id=request.POST.get('cycle_id', f"STRIKE-{PMInferenceRecord.objects.count()+1:05d}"),
            machine_individual=machine_id,
            predicted_class_id=prediction['predicted_class_id'],
            predicted_label=prediction['title'],
            confidence=prediction['confidence_raw'],
            alert_level=prediction['alert_level'],
            subsystem=prediction['subsystem'],
            top_xai=prediction['top_xai'],
            raw_telemetry=prediction['feature_summary']
        )

        messages.success(request, f"Inference complete: {prediction['title']} (Confidence: {prediction['confidence_pct']}%)")

        context = {
            'presets': presets,
            'selected_cycle': target_preset or presets[0],
            'prediction': prediction,
            'benchmark_models': benchmark.get('models', []),
            'classes_catalog': ROCK_DRILL_CLASSES,
            'top_xai_anchors': TOP_XAI_FEATURES_METADATA,
            'recorded_id': record.id,
        }
        return render(request, self.template_name, context)


class CentrifugeMonitorView(View):
    template_name = 'pm/centrifuge.html'

    def get(self, request):
        candidate_anomalies = get_candidate_anomalies(limit=15)
        sensor_stats = get_centrifuge_sensor_stats()

        # Default nominal state
        sim_output = run_streaming_step(
            torque=72.5,
            vibration=0.62,
            temp_solid=66.4,
            temp_liquid=60.8
        )

        context = {
            'sim_output': sim_output,
            'candidate_anomalies': candidate_anomalies,
            'sensor_stats': sensor_stats,
        }
        return render(request, self.template_name, context)

    def post(self, request):
        candidate_anomalies = get_candidate_anomalies(limit=15)
        sensor_stats = get_centrifuge_sensor_stats()

        import math
        from django.http import HttpResponseBadRequest
        try:
            torque = float(request.POST['torque'])
            vibration = float(request.POST['vibration'])
            temp_solid = float(request.POST['temp_solid'])
            temp_liquid = float(request.POST['temp_liquid'])
        except (KeyError, TypeError, ValueError):
            return HttpResponseBadRequest("Invalid or missing centrifuge numeric inputs")
        if not all(math.isfinite(v) for v in (torque, vibration, temp_solid, temp_liquid)):
            return HttpResponseBadRequest("Non-finite centrifuge numeric inputs are not allowed")

        sim_output = run_streaming_step(
            torque=torque,
            vibration=vibration,
            temp_solid=temp_solid,
            temp_liquid=temp_liquid
        )

        # Log event
        CentrifugeStreamEvent.objects.create(
            torque_pct=torque,
            vibration_rms=vibration,
            temp_solid=temp_solid,
            temp_liquid=temp_liquid,
            regime=sim_output.get('regime', 'Normal_Production'),
            expected_vibration=sim_output.get('expected_values', {}).get('expected_Vibration', 0.0),
            expected_temp_solid=sim_output.get('expected_values', {}).get('expected_TempSolid', 0.0),
            composite_anomaly_score=sim_output.get('composite_score', 0.0),
            alert_state=sim_output.get('state', 'NORMAL'),
            is_anomaly=sim_output.get('state', 'NORMAL') in ['WATCH', 'WARNING', 'HIGH']
        )

        if sim_output.get('state') in ['WARNING', 'HIGH']:
            messages.warning(request, f"Centrifuge Anomaly Detected! State: {sim_output.get('state')} (Score: {sim_output.get('composite_score'):.2f})")
        else:
            messages.success(request, f"Telemetry processed: Operating State is {sim_output.get('state')}")

        context = {
            'sim_output': sim_output,
            'candidate_anomalies': candidate_anomalies,
            'sensor_stats': sensor_stats,
            'form_data': {
                'torque': torque,
                'vibration': vibration,
                'temp_solid': temp_solid,
                'temp_liquid': temp_liquid
            }
        }
        return render(request, self.template_name, context)


class VibrationCBMView(View):
    template_name = 'pm/vibration.html'

    def get(self, request):
        from apps.pm.prognostics_service import get_vibration_tracker
        cbm_data = get_vibration_cbm_summary()
        tracker = get_vibration_tracker("CONVEYOR_MOTOR_01")
        prognostics = tracker.compute_prognostic_rul()
        history = tracker.get_trajectory_history(limit=20)
        return render(request, self.template_name, {
            'cbm': cbm_data,
            'prognostics': prognostics,
            'trajectory_history': history
        })


class SimulatorDashboardView(View):
    template_name = 'pm/simulator.html'

    def get(self, request):
        sim = get_simulator()
        pipeline = get_telemetry_pipeline()

        # If no readings yet, synthesize an initial one
        if len(sim.history) == 0:
            sim.generate_single_reading()

        context = {
            'sim_status': sim.get_status(),
            'machines': SIMULATED_MACHINES,
            'recent_readings': sim.get_recent_history(limit=25),
            'pipeline_stats': pipeline.get_pipeline_stats(),
            'latest_prediction': pipeline.get_latest_telemetry(),
            'rejections': pipeline.get_rejection_log(limit=10),
            'scenarios': ['NORMAL', 'GRADUAL_DEGRADATION', 'SUDDEN_ANOMALY', 'SENSOR_FAILURE', 'CUSTOM']
        }
        return render(request, self.template_name, context)


class ModelValidationCenterView(View):
    template_name = 'pm/validation.html'

    def get(self, request):
        suite = get_validation_suite()
        context = {
            'test_catalog': suite.get_test_catalog(),
            'history': suite.history[-15:],
            'machines': SIMULATED_MACHINES
        }
        return render(request, self.template_name, context)
