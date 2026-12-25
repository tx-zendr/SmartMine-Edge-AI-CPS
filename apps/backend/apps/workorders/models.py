import uuid
from django.db import models
from django.contrib.auth.models import User
from django.utils import timezone

class WorkOrder(models.Model):
    PRIORITY_CHOICES = [
        ('NORMAL', 'Normal'),
        ('ADVISORY', 'Advisory'),
        ('WARNING', 'Warning'),
        ('CRITICAL', 'Critical'),
        ('INSPECTION_REQ', 'Inspection Required'),
    ]

    STATUS_CHOICES = [
        ('OPEN', 'Open'),
        ('IN_PROGRESS', 'In Progress'),
        ('RESOLVED', 'Resolved'),
        ('CLOSED', 'Closed'),
    ]

    ASSET_TYPES = [
        ('ROCK_DRILL', 'Hydraulic Percussion Rock Drill'),
        ('CENTRIFUGE', 'CFG-42 Industrial Centrifuge'),
        ('HAUL_TRUCK', 'Heavy Haul Truck'),
        ('SHOVEL', 'Electric Rope Shovel / Loader'),
        ('MOTOR', 'Vibration CBM Electric Motor'),
    ]

    order_id = models.CharField(max_length=30, unique=True, editable=False)
    title = models.CharField(max_length=200)
    asset_id = models.CharField(max_length=100)
    asset_type = models.CharField(max_length=30, choices=ASSET_TYPES, default='ROCK_DRILL')
    subsystem = models.CharField(max_length=120, default='Percussion Hydraulic Circuit')
    priority = models.CharField(max_length=20, choices=PRIORITY_CHOICES, default='WARNING')
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='OPEN')
    fault_code = models.CharField(max_length=100, blank=True, default='')
    confidence = models.FloatField(default=0.0, blank=True)

    assigned_to = models.ForeignKey(User, on_delete=models.SET_NULL, null=True, blank=True, related_name='assigned_workorders')
    created_by = models.ForeignKey(User, on_delete=models.SET_NULL, null=True, blank=True, related_name='created_workorders')

    description = models.TextField()
    action_plan = models.TextField(blank=True, default='')
    resolution_notes = models.TextField(blank=True, default='')

    created_at = models.DateTimeField(default=timezone.now)
    updated_at = models.DateTimeField(auto_now=True)
    resolved_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ['-created_at']

    def save(self, *args, **kwargs):
        if not self.order_id:
            # Generate sequential/unique human-readable ID
            count = WorkOrder.objects.count() + 1
            self.order_id = f"WO-{timezone.now().year}-{count:04d}"
        if self.status in ['RESOLVED', 'CLOSED'] and not self.resolved_at:
            self.resolved_at = timezone.now()
        super().save(*args, **kwargs)

    def __str__(self):
        return f"{self.order_id}: {self.title} ({self.get_priority_display()})"
