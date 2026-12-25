from django.urls import path
from apps.resource_opt.views import ResourceDashboardView

urlpatterns = [
    path('', ResourceDashboardView.as_view(), name='resource_dashboard'),
]
