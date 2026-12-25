"""Extracts diverse presets from real parquet feature sets for the web testing portals."""
import json
from pathlib import Path
import pandas as pd
from src.config import ROCK_DRILL_FEATURES_PARQUET, VIBRATION_FEATURES_PARQUET
from src.pm.inference_rock_drill import FEATURE_NAMES_54
from src.pm.inference_vibration_cbm import VIBRATION_FEATURE_NAMES_73

df_rd = pd.read_parquet(ROCK_DRILL_FEATURES_PARQUET)

fault_targets = [
    (1, "healthy_baseline"),
    (9, "valve_wear_flat"),
    (11, "low_charge_hp_accum"),
    (5, "damaged_return_accum"),
    (3, "missing_a_seal"),
    (8, "low_damper_flow")
]

rd_presets = {}
for cid, cname in fault_targets:
    subset = df_rd[df_rd['fault_label'] == cid]
    if len(subset) > 0:
        rd_presets[cname] = {k: round(float(v), 5) for k, v in subset[FEATURE_NAMES_54].iloc[0].items()}

df_vb = pd.read_parquet(VIBRATION_FEATURES_PARQUET)

vb_presets = {
    "healthy_nominal": {k: round(float(v), 5) for k, v in df_vb.iloc[0][VIBRATION_FEATURE_NAMES_73].items()},
    "moderate_wear": {k: round(float(v), 5) for k, v in df_vb.iloc[len(df_vb)//2][VIBRATION_FEATURE_NAMES_73].items()},
    "severe_pitting": {k: round(float(v), 5) for k, v in df_vb.iloc[-1][VIBRATION_FEATURE_NAMES_73].items()}
}

all_presets = {
    "rock_drill": rd_presets,
    "vibration": vb_presets,
    "cfg42": {
        "normal_production": {
            "Torque": 62.5,
            "Vibration": 3.1,
            "Bearing_Temp_SolidEnd": 48.2,
            "Bearing_Temp_LiquidEnd": 45.1
        },
        "idle_regime": {
            "Torque": 22.0,
            "Vibration": 1.6,
            "Bearing_Temp_SolidEnd": 35.0,
            "Bearing_Temp_LiquidEnd": 33.0
        },
        "thermal_warning": {
            "Torque": 78.4,
            "Vibration": 4.8,
            "Bearing_Temp_SolidEnd": 72.5,
            "Bearing_Temp_LiquidEnd": 66.0
        },
        "severe_vibration_alarm": {
            "Torque": 86.0,
            "Vibration": 10.2,
            "Bearing_Temp_SolidEnd": 79.0,
            "Bearing_Temp_LiquidEnd": 74.0
        }
    }
}

target = Path(__file__).resolve().parent.parent / "apps" / "backend" / "fastapi_edge" / "pmweb" / "sample_presets.json"
target.parent.mkdir(parents=True, exist_ok=True)
with open(target, "w", encoding="utf-8") as f:
    json.dump(all_presets, f, indent=2)

print(f"Expanded presets successfully written to {target}!")
print(f"Rock Drill Presets: {list(rd_presets.keys())}")
print(f"Vibration Presets:  {list(vb_presets.keys())}")
