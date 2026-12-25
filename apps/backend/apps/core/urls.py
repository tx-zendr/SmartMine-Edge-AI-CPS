from django.urls import path
from apps.core.views import DashboardView, CPSArchitectureView, ReportsExplorerView

urlpatterns = [
    path('', DashboardView.as_view(), name='home'),
    path('dashboard/', DashboardView.as_view(), name='dashboard'),
    path('cps/', CPSArchitectureView.as_view(), name='cps_architecture'),
    path('cps/architecture/', CPSArchitectureView.as_view(), name='cps_architecture_alias'),
    path('reports/', ReportsExplorerView.as_view(), name='reports_explorer'),
    path('reports/explorer/', ReportsExplorerView.as_view(), name='reports_explorer_alias'),
]
