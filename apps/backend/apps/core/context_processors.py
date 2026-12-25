from django.conf import settings

def global_context(request):
    """Global context processor for SmartMine platform."""
    from apps.workorders.models import WorkOrder
    try:
        critical_count = WorkOrder.objects.filter(priority='CRITICAL', status__in=['OPEN', 'IN_PROGRESS']).count()
        total_open = WorkOrder.objects.filter(status__in=['OPEN', 'IN_PROGRESS']).count()
    except Exception:
        critical_count = 0
        total_open = 0

    return {
        'APP_NAME': 'SmartMine AI-CPS Enterprise™',
        'APP_VERSION': 'v2.4-Enterprise',
        'CRITICAL_ALERTS_COUNT': critical_count,
        'TOTAL_OPEN_WORKORDERS': total_open,
        'ENTERPRISE_SYSTEM': 'Industrial Machinery & Fleet Operations Cloud',
        'FELLOWSHIP_INFO': 'Industrial Machinery & Fleet Operations Cloud',
    }
