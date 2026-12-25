"""Fuel scenarios only. Weather defaults and heuristic factors are assumptions."""
import math
import os
from typing import Dict, Any, Optional
from pathlib import Path
import pandas as pd
try:
    import joblib
except ImportError:
    joblib = None

BASE_DIR = Path(__file__).resolve().parent.parent.parent

CANONICAL_ENERGY_FEATURES = [
    'vm_MT96L',
    'vm_RTH136',
    'vm_SKT105E',
    'road_quality',
    'elevation_lift_m',
    'is_night_shift',
    'temp_avg_f',
    'temp_max_f',
    'temp_min_f',
    'wind_speed_knots',
    'precipitation_in'
]

_CACHED_ENERGY_MODEL = None

def get_energy_model():
    """Lazily load the verified LightGBM SFC regressor."""
    global _CACHED_ENERGY_MODEL
    if _CACHED_ENERGY_MODEL is None and joblib is not None:
        env_models = os.environ.get('SMARTMINE_MODELS_DIR', '').strip()
        repo_root = BASE_DIR.parent.parent
        candidates = []
        if env_models:
            em = Path(env_models)
            candidates.extend([em / 'model_files' / 'fuel_sfc_lightgbm.joblib', em / 'energy_optimization' / 'fuel_sfc_lightgbm.joblib', em / 'fuel_sfc_lightgbm.joblib'])
        candidates.extend([
            repo_root / 'models' / 'model_files' / 'fuel_sfc_lightgbm.joblib',
            repo_root / 'models' / 'energy_optimization' / 'fuel_sfc_lightgbm.joblib',
            BASE_DIR / 'models' / 'energy_optimization' / 'fuel_sfc_lightgbm.joblib',
        ])
        model_path = next((p for p in candidates if p.exists()), None)
        if model_path is not None:
            try:
                _CACHED_ENERGY_MODEL = joblib.load(str(model_path))
            except Exception:
                _CACHED_ENERGY_MODEL = None
    return _CACHED_ENERGY_MODEL

# Fleet baseline specific fuel consumption parameters (L / (km · t))
VEHICLE_BASELINES = {
    'RTH136': {
        'name': 'RTH136 Heavy Mining Hauler (136t)',
        'base_sfc': 0.0485,
        'standard_payload': 136.0,
        'fuel_tank_cap': 1400,
        'engine_kw': 1120,
    },
    'MT96L': {
        'name': 'MT96L Wide-Body Autonomous Truck (96t)',
        'base_sfc': 0.0465,
        'standard_payload': 96.0,
        'fuel_tank_cap': 900,
        'engine_kw': 783,
    },
    'SKT105E': {
        'name': 'SKT105E Hybrid/Electric Assist Truck (105t)',
        'base_sfc': 0.0392,
        'standard_payload': 105.0,
        'fuel_tank_cap': 650,
        'engine_kw': 560,
    }
}

# Road Quality Index (RQI) rolling resistance multipliers
RQI_MULTIPLIERS = {
    1: 1.28,  # Very Poor (rutted, soft, unmaintained): +28% fuel
    2: 1.15,  # Poor (uneven, loose gravel): +15% fuel
    3: 1.00,  # Average (standard graded haul road): Baseline
    4: 0.92,  # Good (compacted, watered, smooth): -8% fuel
    5: 0.84,  # Excellent (hard-packed treated high-speed haulway): -16% fuel
}

DIESEL_CO2_KG_PER_LITER = 2.68
DIESEL_COST_PER_LITER_INR = 92.50

def calculate_fuel_consumption(
    truck_model: str,
    payload_tons: float,
    haul_distance_km: float,
    elevation_lift_m: float,
    road_quality_index: int = 3,
    shift_name: str = "Day Shift"
) -> Dict[str, Any]:
    """
    Computes expected specific fuel consumption (L/(km·t)), total diesel used,
    CO2 emissions, and potential savings via haul road grading and optimization.
    """
    if (not isinstance(truck_model, str) or truck_model not in VEHICLE_BASELINES
            or road_quality_index not in RQI_MULTIPLIERS
            or not all(math.isfinite(x) for x in (payload_tons, haul_distance_km, elevation_lift_m))
            or payload_tons <= 0 or haul_distance_km <= 0 or elevation_lift_m < 0):
        raise ValueError("Invalid vehicle, road, payload, distance or lift")
    v_info = VEHICLE_BASELINES[truck_model]
    base_sfc = v_info['base_sfc']

    # 1. Road Quality impact
    rqi = int(road_quality_index)
    rqi_factor = RQI_MULTIPLIERS.get(rqi, 1.00)

    # 2. Elevation Lift gradient impact (roughly +0.00015 L/(km·t) per 10m lift)
    elevation_factor = 1.0 + (max(0.0, float(elevation_lift_m)) / 100.0) * 0.16

    # 3. Payload loading efficiency ratio
    payload_ratio = float(payload_tons) / max(1.0, float(v_info['standard_payload']))
    if payload_ratio > 1.15:
        # Overloaded penalty: extra engine strain
        payload_factor = 1.0 + (payload_ratio - 1.0) * 0.4
    elif payload_ratio < 0.85:
        # Underloaded penalty in per-ton efficiency
        payload_factor = 1.0 + (1.0 - payload_ratio) * 0.3
    else:
        payload_factor = 1.0

    # Calculated Specific Fuel Consumption (L / (km · t))
    # Check if LightGBM trained regressor is available
    model = get_energy_model()
    ml_sfc = None
    # Limit ML to model/road/lift strata actually observed in the workbook.
    supported = {("MT96L", 1, 110), ("MT96L", 3, 110), ("RTH136", 1, 95),
                 ("RTH136", 1, 110), ("SKT105E", 1, 110)}
    supported_case = (truck_model, rqi, elevation_lift_m) in supported
    if model is None and supported_case:
        raise RuntimeError("Energy model unavailable")
    if supported_case:
        is_night = 1.0 if 'night' in str(shift_name).lower() else 0.0
        row_feat = {
            'vm_MT96L': 1.0 if truck_model == 'MT96L' else 0.0,
            'vm_RTH136': 1.0 if truck_model == 'RTH136' else 0.0,
            'vm_SKT105E': 1.0 if truck_model == 'SKT105E' else 0.0,
            'road_quality': float(rqi),
            'elevation_lift_m': float(elevation_lift_m),
            'is_night_shift': is_night,
            'temp_avg_f': 65.0,
            'temp_max_f': 75.0,
            'temp_min_f': 55.0,
            'wind_speed_knots': 8.0,
            'precipitation_in': 0.0
        }
        feat_df = pd.DataFrame([row_feat], columns=CANONICAL_ENERGY_FEATURES)
        try:
            pred_arr = model.predict(feat_df)
            ml_sfc = float(pred_arr[0])
        except Exception as error:
            raise RuntimeError("Energy prediction failed") from error
        if not math.isfinite(ml_sfc) or ml_sfc <= 0:
            raise RuntimeError("Invalid energy prediction")

    if ml_sfc is not None and math.isfinite(ml_sfc) and ml_sfc > 0:
        sfc = ml_sfc
        model_source = "LightGBM scenario with default weather"
    else:
        ml_sfc = None
        sfc = base_sfc * rqi_factor * elevation_factor * payload_factor
        model_source = "Heuristic scenario outside model support"

    # Total Ton-Kilometers (t · km)
    tkm = float(payload_tons) * float(haul_distance_km)
    total_fuel_liters = sfc * tkm

    # Fleet baseline reference (with RQI=3 and nominal slope)
    fleet_baseline_sfc = 0.04777
    baseline_fuel = fleet_baseline_sfc * tkm
    fuel_delta_pct = ((total_fuel_liters - baseline_fuel) / (baseline_fuel + 1e-6)) * 100.0

    # Compare two heuristic scenarios. RQI 4 has no observed training rows.
    potential_savings_liters = (base_sfc * max(0, rqi_factor - RQI_MULTIPLIERS[4])
                               * elevation_factor * payload_factor * tkm)

    co2_kg = total_fuel_liters * DIESEL_CO2_KG_PER_LITER
    cost_inr = total_fuel_liters * DIESEL_COST_PER_LITER_INR
    potential_savings_inr = potential_savings_liters * DIESEL_COST_PER_LITER_INR
    potential_co2_avoided_kg = potential_savings_liters * DIESEL_CO2_KG_PER_LITER

    # Efficiency tier
    if sfc < 0.042:
        efficiency_rating = "Excellent (Green)"
        rating_color = "text-emerald-500"
    elif sfc < 0.052:
        efficiency_rating = "Standard Fleet Range"
        rating_color = "text-sky-500"
    elif sfc < 0.065:
        efficiency_rating = "Elevated Consumption"
        rating_color = "text-amber-500"
    else:
        efficiency_rating = "High Inefficiency Alert"
        rating_color = "text-rose-500"

    return {
        'truck_model': truck_model,
        'truck_name': v_info['name'],
        'payload_tons': payload_tons,
        'haul_distance_km': haul_distance_km,
        'elevation_lift_m': elevation_lift_m,
        'rqi': rqi,
        'shift_name': shift_name,
        'sfc': round(sfc, 5),
        'sfc_ml': round(ml_sfc, 5) if ml_sfc is not None else None,
        'model_source': model_source,
        'savings_source': 'Assumed road factors only. No measured saving.',
        'sfc_baseline': round(fleet_baseline_sfc, 5),
        'total_fuel_liters': round(total_fuel_liters, 2),
        'baseline_fuel_liters': round(baseline_fuel, 2),
        'fuel_delta_pct': round(fuel_delta_pct, 1),
        'co2_kg': round(co2_kg, 1),
        'cost_inr': round(cost_inr, 2),
        'potential_savings_liters': round(potential_savings_liters, 2),
        'potential_savings_inr': round(potential_savings_inr, 2),
        'potential_co2_avoided_kg': round(potential_co2_avoided_kg, 1),
        'efficiency_rating': efficiency_rating,
        'rating_color': rating_color,
        'recommendation': _generate_energy_recommendation(rqi, elevation_lift_m, payload_ratio)
    }

def _generate_energy_recommendation(rqi: int, elevation: float, payload_ratio: float) -> str:
    return "Scenario only. Verify load, route and measured fuel before drawing conclusions."
