from django.urls import path
from apps.api.views import (
    health_check_api,
    PredictRockDrillApi,
    StreamCentrifugeApi,
    PredictVibrationApi,
    VibrationPrognosticsApi,
    CalculateFuelApi,
    DispatchRecommendApi,
    DispatchOptimizeApi,
    DispatchHealthDerateApi,
    DispatchShovelBreakdownApi,
    DispatchEcoSpeedApi,
    WorkOrderApi,
    TelemetryIngestApi,
    SimulatorControlApi,
    ModelValidationApi,
    FleetTelemetryApi
)

urlpatterns = [
    path('health/', health_check_api, name='api_health'),
    path('predict/rock-drill/', PredictRockDrillApi.as_view(), name='api_predict_rock_drill'),
    path('predict/vibration/', PredictVibrationApi.as_view(), name='api_predict_vibration'),
    path('prognostics/vibration/', VibrationPrognosticsApi.as_view(), name='api_vibration_prognostics'),
    path('stream/centrifuge/', StreamCentrifugeApi.as_view(), name='api_stream_centrifuge'),
    path('calculate/fuel/', CalculateFuelApi.as_view(), name='api_calculate_fuel'),
    path('dispatch/recommend/', DispatchRecommendApi.as_view(), name='api_dispatch_recommend'),
    path('dispatch/optimize/', DispatchOptimizeApi.as_view(), name='api_dispatch_optimize'),
    path('dispatch/health-derate/', DispatchHealthDerateApi.as_view(), name='api_dispatch_health_derate'),
    path('dispatch/shovel-breakdown/', DispatchShovelBreakdownApi.as_view(), name='api_dispatch_shovel_breakdown'),
    path('dispatch/eco-speed/', DispatchEcoSpeedApi.as_view(), name='api_dispatch_eco_speed'),
    path('work-orders/', WorkOrderApi.as_view(), name='api_workorders'),

    # Unified Multi-Machine Telemetry & Ingestion
    path('telemetry/fleet/', FleetTelemetryApi.as_view(), name='api_telemetry_fleet'),
    path('telemetry/ingest/', TelemetryIngestApi.as_view(), name='api_telemetry_ingest'),
    path('telemetry/latest/', TelemetryIngestApi.as_view(), name='api_telemetry_latest'),

    # Virtual Sensor Simulator Control
    path('simulator/control/', SimulatorControlApi.as_view(), name='api_simulator_control'),
    path('simulator/status/', SimulatorControlApi.as_view(), name='api_simulator_status'),

    # Model Testing & Validation Center
    path('validation/run/', ModelValidationApi.as_view(), name='api_validation_run'),
    path('validation/catalog/', ModelValidationApi.as_view(), name='api_validation_catalog'),
    path('validation/history/', ModelValidationApi.as_view(), name='api_validation_history'),
]
