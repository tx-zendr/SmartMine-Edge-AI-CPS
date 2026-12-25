"""
Predictive Maintenance (PM) Services for SmartMine Edge AI-CPS.
Integrates LightGBM rock drill condition classifier, CFG42 streaming pipeline,
and PHM vibration CBM analytics.
"""

import os
import json
from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
try:
    import joblib
except ImportError:
    joblib = None


BASE_DIR = Path(__file__).resolve().parent.parent.parent

# Class code mapping for PHM 2022 Rock Drill (11 classes)
ROCK_DRILL_CLASSES = {
    0: {
        'code': 'NF',
        'name': 'NF_NoFault',
        'title': 'Nominal Operating State (No Fault)',
        'alert_level': 'Normal',
        'subsystem': 'Percussion Circuit',
        'action': 'Nominal operation confirmed. Continue standard routine inspection interval.',
        'badge': 'bg-emerald-500 text-white',
        'severity_score': 0.0
    },
    1: {
        'code': 'T',
        'name': 'T_ThickerDrillSteel',
        'title': 'Thicker Drill Steel Rod Attached',
        'alert_level': 'Advisory',
        'subsystem': 'Drill String & Shank Adapter',
        'action': 'Rod configuration variation detected; verify drill steel specs in fleet drill log.',
        'badge': 'bg-sky-500 text-white',
        'severity_score': 0.2
    },
    2: {
        'code': 'A',
        'name': 'A_ASealMissing',
        'title': 'A-Seal Missing (High Pressure to Control)',
        'alert_level': 'Warning',
        'subsystem': 'Hydraulic Channel Seals',
        'action': 'Verify the high pressure to control channel seal.',
        'badge': 'bg-amber-500 text-white',
        'severity_score': 0.6
    },
    3: {
        'code': 'B',
        'name': 'B_BSealMissing',
        'title': 'B-Seal Missing (Control to Return)',
        'alert_level': 'Warning',
        'subsystem': 'Hydraulic Channel Seals',
        'action': 'Verify the control to return channel seal.',
        'badge': 'bg-amber-500 text-white',
        'severity_score': 0.65
    },
    4: {
        'code': 'R',
        'name': 'R_DamagedReturnAccumulator',
        'title': 'Damaged Return Line Diaphragm Accumulator',
        'alert_level': 'Critical',
        'subsystem': 'Low-Pressure Return Line Accumulator',
        'action': 'Return line pressure fluctuation detected; prioritize accumulator diaphragm inspection.',
        'badge': 'bg-rose-600 text-white',
        'severity_score': 0.9
    },
    5: {
        'code': 'S',
        'name': 'S_LongerDrillSteel',
        'title': 'Longer Drill Steel Rod Attached',
        'alert_level': 'Advisory',
        'subsystem': 'Drill String & Shank Adapter',
        'action': 'Check the drill steel length against the equipment record.',
        'badge': 'bg-sky-500 text-white',
        'severity_score': 0.2
    },
    6: {
        'code': 'D',
        'name': 'D_DamperOrificeLarger',
        'title': 'Damper Orifice Enlarged / Excessive Clearance',
        'alert_level': 'Warning',
        'subsystem': 'Control Line Outlet',
        'action': 'Damper fluid dissipation rate elevated; inspect damping restriction valve.',
        'badge': 'bg-amber-500 text-white',
        'severity_score': 0.55
    },
    7: {
        'code': 'Q',
        'name': 'Q_LowDamperFlow',
        'title': 'Low Hydraulic Damper Flow Rate',
        'alert_level': 'Warning',
        'subsystem': 'Hydraulic Damper Supply Circuit',
        'action': 'Damping cushion volume insufficient; verify feed circuit pump pressure and flow divider.',
        'badge': 'bg-amber-500 text-white',
        'severity_score': 0.6
    },
    8: {
        'code': 'V',
        'name': 'V_ValveWearFlat',
        'title': 'Main Distributor Valve Land Wear-Flat',
        'alert_level': 'Warning',
        'subsystem': 'Percussion Distributor Spool Valve',
        'action': 'Internal fluid blow-by across spool lands; schedule valve bench test.',
        'badge': 'bg-amber-500 text-white',
        'severity_score': 0.7
    },
    9: {
        'code': 'O',
        'name': 'O_ControlOutletOrificeLarger',
        'title': 'Enlarged Control Line Outlet Orifice',
        'alert_level': 'Warning',
        'subsystem': 'Control Line Outlet',
        'action': 'Verify the control line outlet orifice specification.',
        'badge': 'bg-amber-500 text-white',
        'severity_score': 0.55
    },
    10: {
        'code': 'C',
        'name': 'C_LowChargeHPAccum',
        'title': 'High-Pressure Accumulator Nitrogen Pre-Charge Loss',
        'alert_level': 'Critical',
        'subsystem': 'High-Pressure Supply Line Accumulator',
        'action': 'Severe hydraulic fluid chatter detected! Immediately halt drilling & recharge N2 pre-charge to 110 bar.',
        'badge': 'bg-rose-600 text-white',
        'severity_score': 1.0
    }
}

# The 54 frozen features in exact canonical ordering
CANONICAL_54_FEATURES = [
    # pin (18 features)
    'pin_mean', 'pin_std', 'pin_rms', 'pin_min', 'pin_max', 'pin_ptp', 'pin_median',
    'pin_skew', 'pin_kurt', 'pin_crest', 'pin_shape', 'pin_dom_freq', 'pin_spec_centroid',
    'pin_spec_bandwidth', 'pin_band_0_2k', 'pin_band_2_5k', 'pin_band_5_10k', 'pin_band_10_25k',
    # pdmp (18 features)
    'pdmp_mean', 'pdmp_std', 'pdmp_rms', 'pdmp_min', 'pdmp_max', 'pdmp_ptp', 'pdmp_median',
    'pdmp_skew', 'pdmp_kurt', 'pdmp_crest', 'pdmp_shape', 'pdmp_dom_freq', 'pdmp_spec_centroid',
    'pdmp_spec_bandwidth', 'pdmp_band_0_2k', 'pdmp_band_2_5k', 'pdmp_band_5_10k', 'pdmp_band_10_25k',
    # po (18 features)
    'po_mean', 'po_std', 'po_rms', 'po_min', 'po_max', 'po_ptp', 'po_median',
    'po_skew', 'po_kurt', 'po_crest', 'po_shape', 'po_dom_freq', 'po_spec_centroid',
    'po_spec_bandwidth', 'po_band_0_2k', 'po_band_2_5k', 'po_band_5_10k', 'po_band_10_25k'
]

# Top global SHAP anchors
TOP_XAI_FEATURES_METADATA = [
    {'name': 'pin_band_10_25k', 'channel': 'pin', 'domain': 'Frequency', 'share': 14.31, 'desc': 'Acoustic fluid shock waves in inlet line'},
    {'name': 'po_median', 'channel': 'po', 'domain': 'Time', 'share': 8.90, 'desc': 'Return line steady back-pressure baseline'},
    {'name': 'pin_spec_centroid', 'channel': 'pin', 'domain': 'Frequency', 'share': 6.50, 'desc': 'Spectral centroid shift from fluid cavitation'},
    {'name': 'pdmp_band_2_5k', 'channel': 'pdmp', 'domain': 'Frequency', 'share': 4.94, 'desc': 'Damper chamber hydro-acoustic resonance'},
    {'name': 'pin_max', 'channel': 'pin', 'domain': 'Time', 'share': 3.57, 'desc': 'Peak impact pulse pressure amplitude'},
    {'name': 'po_skew', 'channel': 'po', 'domain': 'Time', 'share': 3.40, 'desc': 'Waveform asymmetry during piston rebound'},
    {'name': 'pin_ptp', 'channel': 'pin', 'domain': 'Time', 'share': 3.26, 'desc': 'Dynamic pressure oscillation span'},
    {'name': 'pin_crest', 'channel': 'pin', 'domain': 'Time', 'share': 3.12, 'desc': 'Crest ratio of impulsive peak to continuous RMS'},
    {'name': 'pdmp_max', 'channel': 'pdmp', 'domain': 'Time', 'share': 3.00, 'desc': 'Maximum cushion peak in damping chamber'},
    {'name': 'pdmp_band_5_10k', 'channel': 'pdmp', 'domain': 'Frequency', 'share': 2.86, 'desc': 'High-frequency leakage turbulence across orifice'}
]

_CACHED_LIGHTGBM_MODEL = None
_CACHED_TREE_EXPLAINER = None

def _model_search_roots() -> List[Path]:
    roots: List[Path] = []
    env_models = os.environ.get('SMARTMINE_MODELS_DIR', '').strip()
    if env_models:
        roots.append(Path(env_models))
    repo_root = BASE_DIR.parent.parent
    roots.extend([repo_root / 'models', BASE_DIR / 'models'])
    return roots


def get_lightgbm_model():
    """Lazily load the verified LightGBM rock drill classifier."""
    global _CACHED_LIGHTGBM_MODEL
    if _CACHED_LIGHTGBM_MODEL is None:
        candidates: List[Path] = []
        for root in _model_search_roots():
            candidates.extend([
                root / 'model_files' / 'lightgbm_production_v1.joblib',
                root / 'model_files' / 'lightgbm_f1.joblib',
                root / 'rock_drill' / 'lightgbm_production_v1.joblib',
                root / 'rock_drill' / 'lightgbm_f1.joblib',
                root / 'predictive_maintenance' / 'phm_rock_drill' / 'benchmarks' / 'lightgbm_production_v1.joblib',
                root / 'predictive_maintenance' / 'phm_rock_drill' / 'benchmarks' / 'lightgbm_f1.joblib',
                root / 'lightgbm_production_v1.joblib',
                root / 'lightgbm_f1.joblib',
            ])
        target_path = next((p for p in candidates if p.exists()), None)

        if joblib is not None and target_path is not None:
            try:
                _CACHED_LIGHTGBM_MODEL = joblib.load(str(target_path))
            except Exception:
                _CACHED_LIGHTGBM_MODEL = None
    return _CACHED_LIGHTGBM_MODEL


def get_tree_explainer():
    """Lazily load and cache shap.TreeExplainer for the LightGBM classifier."""
    global _CACHED_TREE_EXPLAINER
    if _CACHED_TREE_EXPLAINER is None:
        model = get_lightgbm_model()
        if model is not None:
            try:
                import shap
                _CACHED_TREE_EXPLAINER = shap.TreeExplainer(model)
            except Exception:
                _CACHED_TREE_EXPLAINER = None
    return _CACHED_TREE_EXPLAINER


def classify_rock_drill_cycle(feature_dict_or_vector: Dict[str, float], machine_id: str = "Unit 7") -> Dict[str, Any]:
    """
    Runs the frozen LightGBM classifier on a single 54-feature cycle.
    Returns predicted condition, probabilities, alert level, action guidance, and XAI attributions.
    """
    model = get_lightgbm_model()

    # Build DataFrame in exact canonical 54-feature ordering to match training features
    row_dict = {f: float(feature_dict_or_vector[f]) for f in CANONICAL_54_FEATURES}
    if not np.isfinite(list(row_dict.values())).all():
        raise ValueError("Nonfinite pressure features")
    X = pd.DataFrame([row_dict], columns=CANONICAL_54_FEATURES)

    if model is not None:
        probs = model.predict_proba(X)[0]
        if (len(probs) != 11 or not np.isfinite(probs).all() or
                (np.asarray(probs) < 0).any() or not np.isclose(sum(probs),1)):
            raise RuntimeError("Invalid drill probabilities")
        pred_class_idx = int(np.argmax(probs))
        confidence = float(probs[pred_class_idx])
        sorted_indices = np.argsort(probs)[::-1]
        second_best_idx = sorted_indices[1]
        delta_p = confidence - float(probs[second_best_idx])
    else:
        raise RuntimeError("Drill model unavailable. No diagnosis issued.")

    class_info = ROCK_DRILL_CLASSES.get(pred_class_idx, ROCK_DRILL_CLASSES[0])

    # Evaluate 5-tier Maintenance Interpretation Framework
    if confidence < 0.60 or delta_p < 0.15:
        alert_level = 'Inspection Req.'
        action = 'Decision confidence margin low (ΔP < 0.15); flag percussion strike for secondary telemetry review.'
        badge = 'bg-purple-600 text-white'
    else:
        alert_level = class_info['alert_level']
        action = class_info['action']
        badge = class_info['badge']

    # Local XAI Feature Contributions via exact TreeSHAP
    xai_attributions = []
    try:
        explainer = get_tree_explainer()
        if explainer is not None:
            # Compute exact multiclass Shapley values for the predicted class
            shap_output = explainer(X).values # Shape: (1, 54, 11)
            shap_values = shap_output[0, :, pred_class_idx]

            # Rank top features by absolute Shapley contribution
            ranked_indices = np.argsort(np.abs(shap_values))[::-1]
            sum_abs_shap = np.sum(np.abs(shap_values)) + 1e-6

            for f_idx in ranked_indices[:6]:
                fname = CANONICAL_54_FEATURES[f_idx]
                s_val = float(shap_values[f_idx])
                raw_val = row_dict[fname]
                ch = fname.split('_')[0]
                domain = 'Frequency' if any(k in fname for k in ['band', 'spec', 'dom']) else 'Time'

                # Percentage share of total local attribution
                impact_pct = (abs(s_val) / sum_abs_shap) * 100.0

                xai_attributions.append({
                    'feature': fname,
                    'channel': ch,
                    'domain': domain,
                    'impact': round(impact_pct, 2),
                    'value': round(raw_val, 4),
                    'shap_value': round(s_val, 5)
                })
    except Exception:
        import logging
        logging.getLogger(__name__).exception("Local SHAP unavailable")
        xai_attributions = []

    # Prepare all class probabilities
    all_class_probabilities = []
    for c_idx in range(11):
        c_meta = ROCK_DRILL_CLASSES.get(c_idx, {})
        all_class_probabilities.append({
            'class_id': c_idx,
            'code': c_meta.get('code', str(c_idx)),
            'title': c_meta.get('title', f"Class {c_idx}"),
            'alert_level': c_meta.get('alert_level', 'Normal'),
            'probability': round(float(probs[c_idx]) * 100, 2),
            'prob_raw': float(probs[c_idx])
        })
    all_class_probabilities.sort(key=lambda x: x['probability'], reverse=True)

    return {
        'machine_id': machine_id,
        'predicted_class_id': pred_class_idx,
        'code': class_info['code'],
        'name': class_info['name'],
        'title': class_info['title'],
        'alert_level': alert_level,
        'badge': badge,
        'subsystem': class_info['subsystem'],
        'confidence_pct': round(confidence * 100, 2),
        'confidence_raw': confidence,
        'delta_p': round(delta_p, 4),
        'action_plan': action,
        'xai_method': 'TreeSHAP' if xai_attributions else 'unavailable',
        'top_xai': xai_attributions,
        'probabilities': all_class_probabilities,
        'feature_summary': {
            'pin_max': feature_dict_or_vector.get('pin_max', 0.0),
            'pin_rms': feature_dict_or_vector.get('pin_rms', 0.0),
            'pdmp_max': feature_dict_or_vector.get('pdmp_max', 0.0),
            'po_median': feature_dict_or_vector.get('po_median', 0.0),
            'pin_band_10_25k': feature_dict_or_vector.get('pin_band_10_25k', 0.0),
        }
    }


def get_preset_test_cycles() -> List[Dict[str, Any]]:
    """
    Returns verified preset samples from physical drill rigs
    (Unit 7, Unit 8, Unit 3, and Reference Nominal).
    """
    json_path = BASE_DIR / 'apps' / 'pm' / 'preset_cycles.json'
    if json_path.exists():
        try:
            with open(json_path, 'r') as f:
                return json.load(f)
        except Exception:
            pass
    return [
        {
            'id': 'REF_CYC_001',
            'label': 'Machine 3 - Verified Nominal Reference Strike',
            'machine': 'Machine 3 (Reference)',
            'ground_truth': 'Class 0: NF_NoFault',
            'features': {
                'pin_mean': -0.012, 'pin_std': 0.842, 'pin_rms': 0.842, 'pin_min': -1.684, 'pin_max': 2.741,
                'pin_ptp': 4.425, 'pin_median': -0.054, 'pin_skew': 0.621, 'pin_kurt': 0.542, 'pin_crest': 3.255,
                'pin_shape': 1.284, 'pin_dom_freq': 48.8, 'pin_spec_centroid': 1420.5, 'pin_spec_bandwidth': 2140.2,
                'pin_band_0_2k': 0.485, 'pin_band_2_5k': 0.284, 'pin_band_5_10k': 0.142, 'pin_band_10_25k': 0.089,
                'pdmp_mean': 0.015, 'pdmp_std': 0.684, 'pdmp_rms': 0.684, 'pdmp_min': -1.412, 'pdmp_max': 2.154,
                'pdmp_ptp': 3.566, 'pdmp_median': -0.021, 'pdmp_skew': 0.412, 'pdmp_kurt': 0.321, 'pdmp_crest': 3.149,
                'pdmp_shape': 1.265, 'pdmp_dom_freq': 48.8, 'pdmp_spec_centroid': 1650.4, 'pdmp_spec_bandwidth': 2450.1,
                'pdmp_band_0_2k': 0.442, 'pdmp_band_2_5k': 0.312, 'pdmp_band_5_10k': 0.165, 'pdmp_band_10_25k': 0.081,
                'po_mean': -0.005, 'po_std': 0.452, 'po_rms': 0.452, 'po_min': -0.985, 'po_max': 1.624,
                'po_ptp': 2.609, 'po_median': -0.012, 'po_skew': 0.541, 'po_kurt': 0.712, 'po_crest': 3.593,
                'po_shape': 1.312, 'po_dom_freq': 48.8, 'po_spec_centroid': 1250.8, 'po_spec_bandwidth': 1890.4,
                'po_band_0_2k': 0.521, 'po_band_2_5k': 0.264, 'po_band_5_10k': 0.145, 'po_band_10_25k': 0.070
            }
        },
        {
            'id': 'FAULT_HP_ACCUM',
            'label': 'Machine 7 - Severe High-Pressure Accumulator Failure (Class C)',
            'machine': 'Validation Unit 7',
            'ground_truth': 'Class 10: C_LowChargeHPAccum',
            'features': {
                'pin_mean': 0.185, 'pin_std': 1.842, 'pin_rms': 1.851, 'pin_min': -2.941, 'pin_max': 5.892,
                'pin_ptp': 8.833, 'pin_median': 0.045, 'pin_skew': 1.421, 'pin_kurt': 3.842, 'pin_crest': 3.183,
                'pin_shape': 1.485, 'pin_dom_freq': 97.6, 'pin_spec_centroid': 4820.5, 'pin_spec_bandwidth': 5640.2,
                'pin_band_0_2k': 0.125, 'pin_band_2_5k': 0.214, 'pin_band_5_10k': 0.342, 'pin_band_10_25k': 0.319,
                'pdmp_mean': -0.045, 'pdmp_std': 0.984, 'pdmp_rms': 0.985, 'pdmp_min': -2.112, 'pdmp_max': 3.454,
                'pdmp_ptp': 5.566, 'pdmp_median': -0.081, 'pdmp_skew': 0.812, 'pdmp_kurt': 1.421, 'pdmp_crest': 3.507,
                'pdmp_shape': 1.345, 'pdmp_dom_freq': 48.8, 'pdmp_spec_centroid': 2650.4, 'pdmp_spec_bandwidth': 3450.1,
                'pdmp_band_0_2k': 0.282, 'pdmp_band_2_5k': 0.352, 'pdmp_band_5_10k': 0.245, 'pdmp_band_10_25k': 0.121,
                'po_mean': 0.085, 'po_std': 0.852, 'po_rms': 0.856, 'po_min': -1.785, 'po_max': 3.124,
                'po_ptp': 4.909, 'po_median': 0.052, 'po_skew': 0.941, 'po_kurt': 1.912, 'po_crest': 3.649,
                'po_shape': 1.392, 'po_dom_freq': 97.6, 'po_spec_centroid': 2850.8, 'po_spec_bandwidth': 3290.4,
                'po_band_0_2k': 0.241, 'po_band_2_5k': 0.364, 'po_band_5_10k': 0.265, 'po_band_10_25k': 0.130
            }
        },
        {
            'id': 'FAULT_DAMPER_SEAL',
            'label': 'Machine 8 - Missing Damper B-Seal Leakage (Class B)',
            'machine': 'Validation Unit 8',
            'ground_truth': 'Class 3: B_BSealMissing',
            'features': {
                'pin_mean': -0.025, 'pin_std': 0.912, 'pin_rms': 0.912, 'pin_min': -1.841, 'pin_max': 3.141,
                'pin_ptp': 4.982, 'pin_median': -0.042, 'pin_skew': 0.712, 'pin_kurt': 0.842, 'pin_crest': 3.444,
                'pin_shape': 1.295, 'pin_dom_freq': 48.8, 'pin_spec_centroid': 1850.5, 'pin_spec_bandwidth': 2440.2,
                'pin_band_0_2k': 0.425, 'pin_band_2_5k': 0.314, 'pin_band_5_10k': 0.172, 'pin_band_10_25k': 0.089,
                'pdmp_mean': 0.245, 'pdmp_std': 1.484, 'pdmp_rms': 1.504, 'pdmp_min': -2.812, 'pdmp_max': 4.854,
                'pdmp_ptp': 7.666, 'pdmp_median': 0.181, 'pdmp_skew': 1.112, 'pdmp_kurt': 2.321, 'pdmp_crest': 3.227,
                'pdmp_shape': 1.425, 'pdmp_dom_freq': 48.8, 'pdmp_spec_centroid': 3850.4, 'pdmp_spec_bandwidth': 4450.1,
                'pdmp_band_0_2k': 0.182, 'pdmp_band_2_5k': 0.252, 'pdmp_band_5_10k': 0.365, 'pdmp_band_10_25k': 0.201,
                'po_mean': -0.045, 'po_std': 0.652, 'po_rms': 0.654, 'po_min': -1.385, 'po_max': 2.224,
                'po_ptp': 3.609, 'po_median': -0.032, 'po_skew': 0.641, 'po_kurt': 0.912, 'po_crest': 3.401,
                'po_shape': 1.332, 'po_dom_freq': 48.8, 'po_spec_centroid': 1650.8, 'po_spec_bandwidth': 2290.4,
                'po_band_0_2k': 0.441, 'po_band_2_5k': 0.324, 'po_band_5_10k': 0.165, 'po_band_10_25k': 0.070
            }
        },
        {
            'id': 'FAULT_ORIFICE_FLOW',
            'label': 'Machine 3 - Low Damper Flow Rate Anomaly (Class Q)',
            'machine': 'Test Unit 3',
            'ground_truth': 'Class 7: Q_LowDamperFlow',
            'features': {
                'pin_mean': -0.015, 'pin_std': 0.885, 'pin_rms': 0.885, 'pin_min': -1.721, 'pin_max': 2.891,
                'pin_ptp': 4.612, 'pin_median': -0.035, 'pin_skew': 0.654, 'pin_kurt': 0.621, 'pin_crest': 3.267,
                'pin_shape': 1.289, 'pin_dom_freq': 48.8, 'pin_spec_centroid': 1520.5, 'pin_spec_bandwidth': 2210.2,
                'pin_band_0_2k': 0.465, 'pin_band_2_5k': 0.294, 'pin_band_5_10k': 0.152, 'pin_band_10_25k': 0.089,
                'pdmp_mean': -0.315, 'pdmp_std': 0.512, 'pdmp_rms': 0.601, 'pdmp_min': -1.212, 'pdmp_max': 1.454,
                'pdmp_ptp': 2.666, 'pdmp_median': -0.281, 'pdmp_skew': -0.412, 'pdmp_kurt': 0.421, 'pdmp_crest': 2.419,
                'pdmp_shape': 1.215, 'pdmp_dom_freq': 48.8, 'pdmp_spec_centroid': 1250.4, 'pdmp_spec_bandwidth': 1850.1,
                'pdmp_band_0_2k': 0.582, 'pdmp_band_2_5k': 0.252, 'pdmp_band_5_10k': 0.115, 'pdmp_band_10_25k': 0.051,
                'po_mean': -0.012, 'po_std': 0.482, 'po_rms': 0.482, 'po_min': -1.025, 'po_max': 1.724,
                'po_ptp': 2.749, 'po_median': -0.018, 'po_skew': 0.561, 'po_kurt': 0.742, 'po_crest': 3.577,
                'po_shape': 1.315, 'po_dom_freq': 48.8, 'po_spec_centroid': 1310.8, 'po_spec_bandwidth': 1920.4,
                'po_band_0_2k': 0.501, 'po_band_2_5k': 0.284, 'po_band_5_10k': 0.145, 'po_band_10_25k': 0.070
            }
        }
    ]


def get_pm_benchmark_data() -> Dict[str, Any]:
    """Loads empirical benchmark results comparing 8 models from CSV."""
    env_reports = os.environ.get('SMARTMINE_REPORTS_DIR', '').strip()
    candidates = [
        Path(env_reports) / 'pm' / 'pm_model_benchmark_results.csv' if env_reports else None,
        BASE_DIR.parent.parent / 'reports' / 'pm' / 'pm_model_benchmark_results.csv',
        BASE_DIR / 'reports' / 'pm' / 'pm_model_benchmark_results.csv',
    ]
    csv_path = next((p for p in candidates if p is not None and p.exists()), None)
    if csv_path is not None:
        df = pd.read_csv(csv_path)
        records = df.to_dict(orient='records')
        # Clean formatting
        for r in records:
            r['macro_f1_fmt'] = f"{r['macro_f1_mean']:.4f} ± {r['macro_f1_std']:.4f}"
            r['bal_acc_fmt'] = f"{r['balanced_acc_mean']:.4f}"
            r['acc_fmt'] = f"{r['accuracy_mean']:.4f}"
            r['worst_fmt'] = f"{r['worst_fold_macro_f1']:.4f}"
            r['size_fmt'] = f"{r['model_size_mb']:.3f} MB"
            r['lat_fmt'] = f"{r['cpu_latency_med_ms']:.2f} ms"
        return {'models': records}
    return {'models': []}
