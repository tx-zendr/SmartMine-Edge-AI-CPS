from django.urls import path
from apps.energy.views import EnergyDashboardView

urlpatterns = [
    path('', EnergyDashboardView.as_view(), name='energy_dashboard'),
]
