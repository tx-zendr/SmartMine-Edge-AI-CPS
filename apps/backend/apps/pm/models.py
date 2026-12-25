from django.db import models
from django.utils import timezone

class PMInferenceRecord(models.Model):
    """Logs real-time and audited rock drill condition classifications."""
    cycle_id = models.CharField(max_length=60)
    machine_individual = models.CharField(max_length=40, default='Unit 7')
    predicted_class_id = models.IntegerField(default=1)
    predicted_label = models.CharField(max_length=80)
    confidence = models.FloatField(default=0.0)
    alert_level = models.CharField(max_length=30, default='Normal')
    subsystem = models.CharField(max_length=100, default='Percussion Circuit')
    top_xai = models.JSONField(default=list, blank=True)
    raw_telemetry = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(default=timezone.now)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f"{self.cycle_id} - {self.predicted_label} ({self.confidence*100:.1f}%)"


class CentrifugeStreamEvent(models.Model):
    """Logs streaming telemetry points and anomaly evaluations for Sulzer CFG-42."""
    timestamp = models.DateTimeField(default=timezone.now)
    torque_pct = models.FloatField()
    vibration_rms = models.FloatField()
    temp_solid = models.FloatField()
    temp_liquid = models.FloatField()
    regime = models.CharField(max_length=40)
    expected_vibration = models.FloatField()
    expected_temp_solid = models.FloatField()
    composite_anomaly_score = models.FloatField()
    alert_state = models.CharField(max_length=30)
    is_anomaly = models.BooleanField(default=False)

    class Meta:
        ordering = ['-timestamp']

    def __str__(self):
        return f"CFG-42 @ {self.timestamp}: {self.alert_state} (Score: {self.composite_anomaly_score:.2f})"
