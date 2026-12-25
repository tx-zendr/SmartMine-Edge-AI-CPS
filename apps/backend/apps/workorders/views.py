from django.shortcuts import render, get_object_or_404, redirect
from django.views import View
from django.views.generic import ListView, DetailView, CreateView, UpdateView, DeleteView
from django.urls import reverse_lazy
from django.contrib import messages
from django.db.models import Q
from apps.workorders.models import WorkOrder
from apps.workorders.forms import WorkOrderForm

class WorkOrderListView(ListView):
    model = WorkOrder
    template_name = 'workorders/list.html'
    context_object_name = 'workorders'
    paginate_by = 12

    def get_queryset(self):
        qs = super().get_queryset()
        status_filter = self.request.GET.get('status')
        priority_filter = self.request.GET.get('priority')
        asset_type_filter = self.request.GET.get('asset_type')
        q = self.request.GET.get('q')

        if status_filter:
            qs = qs.filter(status=status_filter)
        if priority_filter:
            qs = qs.filter(priority=priority_filter)
        if asset_type_filter:
            qs = qs.filter(asset_type=asset_type_filter)
        if q:
            qs = qs.filter(
                Q(order_id__icontains=q) |
                Q(title__icontains=q) |
                Q(asset_id__icontains=q) |
                Q(fault_code__icontains=q)
            )
        return qs

    def get_context_data(self, **kwargs):
        context = super().get_context_data(**kwargs)
        qs = self.get_queryset()
        context['kanban_open'] = qs.filter(status='OPEN')
        context['kanban_in_progress'] = qs.filter(status='IN_PROGRESS')
        context['kanban_resolved'] = qs.filter(status='RESOLVED')
        context['kanban_closed'] = qs.filter(status='CLOSED')
        context['status_choices'] = WorkOrder.STATUS_CHOICES
        context['priority_choices'] = WorkOrder.PRIORITY_CHOICES
        context['asset_types'] = WorkOrder.ASSET_TYPES
        context['current_status'] = self.request.GET.get('status', '')
        context['current_priority'] = self.request.GET.get('priority', '')
        context['current_q'] = self.request.GET.get('q', '')
        return context



class WorkOrderCreateView(CreateView):
    model = WorkOrder
    form_class = WorkOrderForm
    template_name = 'workorders/create.html'
    success_url = reverse_lazy('workorder_list')

    def get_initial(self):
        initial = super().get_initial()
        # Allow pre-filling from query params (e.g. from PM inference alert)
        title = self.request.GET.get('title')
        asset_id = self.request.GET.get('asset_id')
        priority = self.request.GET.get('priority')
        subsystem = self.request.GET.get('subsystem')
        fault_code = self.request.GET.get('fault_code')
        action_plan = self.request.GET.get('action_plan')
        confidence = self.request.GET.get('confidence')

        if title:
            initial['title'] = title
        if asset_id:
            initial['asset_id'] = asset_id
        if priority:
            initial['priority'] = priority
        if subsystem:
            initial['subsystem'] = subsystem
        if fault_code:
            initial['fault_code'] = fault_code
        if action_plan:
            initial['action_plan'] = action_plan
        if confidence:
            try:
                initial['confidence'] = float(confidence)
            except ValueError:
                pass
        return initial

    def form_valid(self, form):
        if self.request.user.is_authenticated:
            form.instance.created_by = self.request.user
        messages.success(self.request, f"Work Order {form.instance.order_id or 'New'} created successfully.")
        return super().form_valid(form)


class WorkOrderDetailView(DetailView):
    model = WorkOrder
    template_name = 'workorders/detail.html'
    context_object_name = 'workorder'


class WorkOrderUpdateView(UpdateView):
    model = WorkOrder
    form_class = WorkOrderForm
    template_name = 'workorders/update.html'
    context_object_name = 'workorder'

    def get_success_url(self):
        return reverse_lazy('workorder_detail', kwargs={'pk': self.object.pk})

    def form_valid(self, form):
        messages.success(self.request, f"Work Order {self.object.order_id} updated successfully.")
        return super().form_valid(form)


class WorkOrderDeleteView(DeleteView):
    model = WorkOrder
    template_name = 'workorders/confirm_delete.html'
    context_object_name = 'workorder'
    success_url = reverse_lazy('workorder_list')

    def form_valid(self, form):
        order_id = self.object.order_id
        messages.warning(self.request, f"Work Order {order_id} was removed.")
        return super().form_valid(form)
