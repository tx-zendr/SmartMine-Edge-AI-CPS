from django.urls import path
from apps.pm.views import (
    RockDrillClassifierView,
    CentrifugeMonitorView,
    VibrationCBMView,
    SimulatorDashboardView,
    ModelValidationCenterView
)

urlpatterns = [
    path('', RockDrillClassifierView.as_view(), name='pm_home'),
    path('rock-drill/', RockDrillClassifierView.as_view(), name='pm_rock_drill'),
    path('centrifuge/', CentrifugeMonitorView.as_view(), name='pm_centrifuge'),
    path('vibration/', VibrationCBMView.as_view(), name='pm_vibration'),
    path('simulator/', SimulatorDashboardView.as_view(), name='pm_simulator'),
    path('validation/', ModelValidationCenterView.as_view(), name='pm_validation'),
]
