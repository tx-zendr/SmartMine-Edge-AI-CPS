"""
Main URL Configuration for SmartMine Edge AI-CPS.
"""

from pathlib import Path
from django.contrib import admin
from django.urls import path, include
from django.conf import settings
from django.conf.urls.static import static

urlpatterns = [
    path('admin/', admin.site.urls),
    path('', include('apps.core.urls')),
    path('pm/', include('apps.pm.urls')),
    path('energy/', include('apps.energy.urls')),
    path('resource/', include('apps.resource_opt.urls')),
    path('work-orders/', include('apps.workorders.urls')),
    path('workorders/', include('apps.workorders.urls')),
    path('accounts/', include('apps.accounts.urls')),
    path('api/', include('apps.api.urls')),
]

if settings.DEBUG:
    urlpatterns += static(settings.STATIC_URL, document_root=settings.STATIC_ROOT)
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
    reports_dir = Path(getattr(settings, 'REPORTS_DIR', settings.BASE_DIR / 'reports'))
    if reports_dir.exists():
        urlpatterns += static('/reports/', document_root=str(reports_dir))
