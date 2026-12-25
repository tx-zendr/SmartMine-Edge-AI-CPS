from django.urls import path
from apps.workorders.views import (
    WorkOrderListView,
    WorkOrderCreateView,
    WorkOrderDetailView,
    WorkOrderUpdateView,
    WorkOrderDeleteView
)

urlpatterns = [
    path('', WorkOrderListView.as_view(), name='workorder_list'),
    path('create/', WorkOrderCreateView.as_view(), name='workorder_create'),
    path('<int:pk>/', WorkOrderDetailView.as_view(), name='workorder_detail'),
    path('<int:pk>/edit/', WorkOrderUpdateView.as_view(), name='workorder_update'),
    path('<int:pk>/delete/', WorkOrderDeleteView.as_view(), name='workorder_delete'),
]
