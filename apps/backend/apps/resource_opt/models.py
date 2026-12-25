from django.db import models
from django.utils import timezone

class DispatchSimulationRecord(models.Model):
    shovel_id = models.CharField(max_length=40, default='SH001 (P&H 4100XPC)')
    truck_model = models.CharField(max_length=40, default='KOM 980E')
    pit_bench = models.CharField(max_length=60, default='North Pit Bench 14')
    payload_tons = models.FloatField(default=360.0)
    haul_distance_km = models.FloatField(default=3.2)
    current_queue_trucks = models.IntegerField(default=1)

    spot_time_mins = models.FloatField(default=0.8)
    load_time_mins = models.FloatField(default=2.5)
    haul_time_mins = models.FloatField(default=6.8)
    dump_time_mins = models.FloatField(default=1.1)
    empty_return_time_mins = models.FloatField(default=5.4)
    total_cycle_mins = models.FloatField(default=16.6)

    match_factor = models.FloatField(default=0.94)
    dispatch_status = models.CharField(max_length=40, default='OPTIMAL')
    recommendation = models.TextField()
    created_at = models.DateTimeField(default=timezone.now)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f"{self.shovel_id} -> {self.truck_model} (Cycle: {self.total_cycle_mins:.1f}m)"
