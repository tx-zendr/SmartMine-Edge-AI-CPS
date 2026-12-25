from django.db import models
from django.utils import timezone

class FuelSimulationRecord(models.Model):
    TRUCK_MODELS = [
        ('MT96L', 'MT96L Wide-Body Autonomous Truck (96t)'),
        ('RTH136', 'RTH136 Heavy Mining Hauler (136t)'),
        ('SKT105E', 'SKT105E Electric/Hybrid Haul Truck (105t)'),
    ]

    truck_model = models.CharField(max_length=30, choices=TRUCK_MODELS, default='RTH136')
    payload_tons = models.FloatField(default=130.0)
    haul_distance_km = models.FloatField(default=4.5)
    elevation_lift_m = models.FloatField(default=85.0)
    road_quality_index = models.IntegerField(default=4)  # 1 (poor) to 5 (excellent)
    shift_name = models.CharField(max_length=40, default='Day Shift')

    predicted_consumption_l_per_kmt = models.FloatField()
    total_fuel_liters = models.FloatField()
    baseline_comparison_delta = models.FloatField()  # percentage difference vs fleet baseline
    estimated_co2_kg = models.FloatField()
    created_at = models.DateTimeField(default=timezone.now)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f"{self.truck_model} - {self.predicted_consumption_l_per_kmt:.5f} L/(km·t)"
