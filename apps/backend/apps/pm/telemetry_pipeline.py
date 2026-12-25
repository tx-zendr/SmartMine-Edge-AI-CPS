"""
Telemetry Ingestion & PM Inference Pipeline for SmartMine Edge AI-CPS.
======================================================================
Coordinates:
1. Input validation & schema checking (bounds, types, timestamps)
2. Data cleaning & handling of missing/malformed readings
3. Feature extraction & canonical ordering
4. Existing PM model execution (CFG-42 Huber Causal, Rock Drill LightGBM, Vibration CBM)
5. Structured prediction envelope generation
6. Audit logging into database and memory ring buffer
"""

import time
import math
import threading
import numpy as np
from datetime import datetime, timezone
from collections import deque, defaultdict
from typing import Dict, Any, List, Optional, Tuple

from src.pm.cfg42_constants import SENSOR_BOUNDS
from src.pm.cfg42_streaming_pipeline import CFG42StreamingPipeline
from apps.pm.services import (
    classify_rock_drill_cycle,
    CANONICAL_54_FEATURES,
    ROCK_DRILL_CLASSES
)
from apps.pm.vibration_service import classify_motor_vibration
from apps.pm.models import PMInferenceRecord, CentrifugeStreamEvent
from apps.workorders.models import WorkOrder

FS_ROCK_DRILL = 50000.0

def compute_fast_channel_features(sig: np.ndarray, ch: str) -> Dict[str, float]:
    """
    Numpy-accelerated computation of 18 canonical statistical and spectral features
    for a single 50 kHz pressure waveform channel.
    """
    sig = np.asarray(sig, dtype=np.float64)
    n = len(sig)
    if n == 0:
        return {}
    mean_val = float(np.mean(sig))
    diff = sig - mean_val
    sq_diff = diff**2
    var_val = float(np.mean(sq_diff))
    std_val = float(np.sqrt(max(0.0, var_val)))
    rms_val = float(np.sqrt(np.mean(sig**2)))
    min_val = float(np.min(sig))
    max_val = float(np.max(sig))
    ptp_val = max_val - min_val
    median_val = float(np.median(sig))

    # Skewness and Kurtosis via moments
    m3 = float(np.mean(diff**3))
    m4 = float(np.mean(diff**4))
    skew_val = float(m3 / (std_val**3 + 1e-8))
    kurt_val = float((m4 / (var_val**2 + 1e-8)) - 3.0)

    crest_val = float(max(abs(min_val), abs(max_val)) / (rms_val + 1e-8))
    shape_val = float(rms_val / (np.mean(np.abs(sig)) + 1e-8))

    # Frequency domain via rfft
    freqs = np.fft.rfftfreq(n, d=1.0/FS_ROCK_DRILL)
    mag = np.abs(np.fft.rfft(sig))
    power = mag**2
    total_power = float(np.sum(power) + 1e-12)

    # Dominant frequency
    dom_idx = int(np.argmax(mag[1:]) + 1) if len(mag) > 1 else 0
    dom_freq = float(freqs[dom_idx])

    # Spectral centroid & bandwidth
    spec_centroid = float(np.sum(freqs * power) / total_power)
    spec_bandwidth = float(np.sqrt(max(0.0, np.sum(((freqs - spec_centroid)**2) * power) / total_power)))

    # Band power ratios
    mask_0_2k = freqs < 2000
    mask_2_5k = (freqs >= 2000) & (freqs < 5000)
    mask_5_10k = (freqs >= 5000) & (freqs < 10000)
    mask_10_25k = (freqs >= 10000) & (freqs <= 25000)

    band_0_2k = float(np.sum(power[mask_0_2k]) / total_power)
    band_2_5k = float(np.sum(power[mask_2_5k]) / total_power)
    band_5_10k = float(np.sum(power[mask_5_10k]) / total_power)
    band_10_25k = float(np.sum(power[mask_10_25k]) / total_power)

    return {
        f"{ch}_mean": mean_val,
        f"{ch}_std": std_val,
        f"{ch}_rms": rms_val,
        f"{ch}_min": min_val,
        f"{ch}_max": max_val,
        f"{ch}_ptp": ptp_val,
        f"{ch}_median": median_val,
        f"{ch}_skew": skew_val,
        f"{ch}_kurt": kurt_val,
        f"{ch}_crest": crest_val,
        f"{ch}_shape": shape_val,
        f"{ch}_dom_freq": dom_freq,
        f"{ch}_spec_centroid": spec_centroid,
        f"{ch}_spec_bandwidth": spec_bandwidth,
        f"{ch}_band_0_2k": band_0_2k,
        f"{ch}_band_2_5k": band_2_5k,
        f"{ch}_band_5_10k": band_5_10k,
        f"{ch}_band_10_25k": band_10_25k,
    }


class TelemetryPipeline:
    """
    Unified telemetry ingestion and predictive maintenance inference coordinator.
    """

    def __init__(self, max_buffer: int = 500, max_gap_seconds: float = 300.0):
        self._lock = threading.RLock()
        self.max_buffer = max_buffer
        self.max_gap_seconds = float(max_gap_seconds)
        self.processed_history: deque = deque(maxlen=max_buffer)
        self.rejection_log: deque = deque(maxlen=200)
        self.centrifuges = defaultdict(CFG42StreamingPipeline)
        self.prev_timestamps: Dict[tuple, datetime] = {}
        self._db_hydrated = False
        self.stats = {
            'total_received': 0,
            'successful_inferences': 0,
            'rejected_inputs': 0,
            'inference_errors': 0,
            'avg_latency_ms': 0.0,
            'last_latency_ms': 0.0
        }

    def hydrate_from_db(self) -> int:
        """Restore latest persisted live timestamps across restarts."""
        with self._lock:
            hydrated = 0
            try:
                latest_cfg = CentrifugeStreamEvent.objects.order_by('-timestamp').first()
                if latest_cfg is not None:
                    key = ('CFG42_CENTRIFUGE', False, 'default')
                    if key not in self.prev_timestamps:
                        self.prev_timestamps[key] = latest_cfg.timestamp
                        hydrated += 1
                self._db_hydrated = True
            except Exception:
                pass
            return hydrated

    def reset_pipeline_state(self):
        """Reset internal pipelines and counters."""
        with self._lock:
            self.centrifuges.clear()
            self.prev_timestamps.clear()
            self.processed_history.clear()
            self.rejection_log.clear()
            self._db_hydrated = False
            self.stats = {
                'total_received': 0,
                'successful_inferences': 0,
                'rejected_inputs': 0,
                'inference_errors': 0,
                'avg_latency_ms': 0.0,
                'last_latency_ms': 0.0
            }

    def validate_telemetry(self, raw_telemetry: Dict[str, Any]) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
        """
        Validates telemetry schema, types, timestamp monotonicity, and physical bounds.
        Returns: (is_valid, reason, cleaned_telemetry)
        """
        if not isinstance(raw_telemetry, dict):
            return False, "Payload must be a JSON object", None

        # 1. Machine identifier check
        machine_id = raw_telemetry.get('machine_id')
        if not isinstance(machine_id, str) or not machine_id.strip():
            return False, "Missing required 'machine_id' field", None

        # 2. Timestamp check
        ts_raw = raw_telemetry.get('timestamp')
        if not ts_raw:
            return False, "Missing required 'timestamp' field", None

        try:
            if isinstance(ts_raw, str):
                ts_dt = datetime.fromisoformat(ts_raw.replace('Z', '+00:00'))
            elif isinstance(ts_raw, datetime):
                ts_dt = ts_raw
            else:
                return False, f"Invalid timestamp type: {type(ts_raw)}", None
        except Exception as e:
            return False, f"Unparseable ISO timestamp: {ts_raw} ({e})", None

        # Timestamp monotonicity and stale-gap check (scoped by asset, mode, channel)
        gap_seconds = None
        stale_gap = False
        channel = str(raw_telemetry.get("channel") or raw_telemetry.get("sensor_channel") or "default")
        stream = (machine_id, bool(raw_telemetry.get("is_simulated", False)), channel)
        if stream in self.prev_timestamps:
            prev_ts = self.prev_timestamps[stream]
            if (ts_dt.utcoffset() is None) != (prev_ts.utcoffset() is None):
                return False, "Inconsistent timezone", None
            if ts_dt < prev_ts:
                return False, f"Out-of-order timestamp: {ts_dt} < previous {prev_ts}", None
            if ts_dt == prev_ts:
                return False, f"Duplicate/stale timestamp detected: {ts_dt}", None
            gap_seconds = (ts_dt - prev_ts).total_seconds()
            if gap_seconds > self.max_gap_seconds:
                stale_gap = True

        # 3. Sensors dictionary check
        sensors = raw_telemetry.get('sensors')
        if sensors is None:
            sensors = {k: v for k, v in raw_telemetry.items() if k not in ['machine_id', 'timestamp', 'scenario', 'is_simulated', 'features', 'machine_name', 'machine_type', 'injected_event', 'step_index', 'raw_waveforms']}

        # Separate raw waveforms (e.g., fast pressure channels pin, pdmp, po) from scalar sensors
        waveform_keys = ['pin', 'pdmp', 'po']
        nested = raw_telemetry.get("raw_waveforms", {})
        if not isinstance(sensors, dict) or not isinstance(nested, dict):
            return False, "Expected channel dictionaries", None
        cleaned_waveforms = {}
        for wk in waveform_keys:
            if wk in nested:
                cleaned_waveforms[wk] = nested[wk]
            elif wk in sensors:
                wval = sensors[wk]
                if isinstance(wval, (list, tuple, np.ndarray)):
                    cleaned_waveforms[wk] = wval
            elif wk in raw_telemetry:
                wval = raw_telemetry[wk]
                if isinstance(wval, (list, tuple, np.ndarray)):
                    cleaned_waveforms[wk] = wval

        scalar_sensors = {k: v for k, v in sensors.items() if k not in waveform_keys}

        if not isinstance(sensors, dict) or (not scalar_sensors and not cleaned_waveforms and not raw_telemetry.get('features')):
            return False, "Missing or empty 'sensors' data dictionary", None

        # Machine-specific required channels check
        if 'CFG42' in machine_id or 'CENTRIFUGE' in machine_id:
            required_channels = ['Torque', 'Vibration', 'Bearing_Temp_SolidEnd', 'Bearing_Temp_LiquidEnd']
            for req in required_channels:
                if req not in scalar_sensors:
                    return False, f"Missing required telemetry channel: {req}", None

        # 4. Value validation & bounds checking for scalar sensors
        cleaned_sensors = {}
        for key, val in scalar_sensors.items():
            if val is None:
                return False, f"Null sensor value for channel '{key}'", None

            if isinstance(val, bool) or not isinstance(val, (int, float)):
                return False, f"Non-numeric reading in channel '{key}' (type={type(val).__name__})", None

            val_float = float(val)
            if math.isnan(val_float):
                return False, f"NaN value in channel '{key}'", None
            if math.isinf(val_float):
                return False, f"Infinite value in channel '{key}'", None

            # Physical bounds check
            bounds = SENSOR_BOUNDS.get(key)
            if bounds:
                if val_float < bounds['min'] or val_float > bounds['max']:
                    return False, f"Physical bounds violation for '{key}': {val_float} not in [{bounds['min']}, {bounds['max']}]", None

            cleaned_sensors[key] = val_float

        if "ROCK_DRILL" in machine_id or "RIG" in machine_id:
            if cleaned_waveforms:
                try:
                    sample_rate_hz = raw_telemetry.get("sample_rate_hz")
                    if (
                        sample_rate_hz is None
                        or isinstance(sample_rate_hz, bool)
                        or not isinstance(sample_rate_hz, (int, float))
                        or float(sample_rate_hz) != FS_ROCK_DRILL
                    ):
                        raise ValueError("Explicit 50 kHz sample_rate_hz required")
                    channels = [np.asarray(cleaned_waveforms[k], dtype=float) for k in waveform_keys]
                    if (len({a.shape for a in channels}) != 1 or
                            any(a.ndim != 1 or a.size <= 100 or not np.isfinite(a).all() for a in channels)):
                        raise ValueError
                except (KeyError, TypeError, ValueError, OverflowError):
                    return False, "Expected three aligned finite 50 kHz waveforms with explicit sample_rate_hz=50000", None
                raw_telemetry = dict(raw_telemetry, features=None)
            else:
                features = raw_telemetry.get("features") or cleaned_sensors
                if not isinstance(features, dict) or any(
                        isinstance(features.get(k), bool) or not isinstance(features.get(k), (int, float)) or not math.isfinite(features[k])
                        for k in CANONICAL_54_FEATURES):
                    return False, "Expected 54 finite drill features", None

        cleaned_telemetry = dict(raw_telemetry)
        cleaned_telemetry['sensors'] = cleaned_sensors
        cleaned_telemetry['raw_waveforms'] = cleaned_waveforms
        cleaned_telemetry['timestamp_dt'] = ts_dt
        cleaned_telemetry['stream_key'] = stream
        cleaned_telemetry['gap_seconds'] = round(gap_seconds, 3) if gap_seconds is not None else None
        cleaned_telemetry['stale_gap'] = stale_gap
        return True, "Valid", cleaned_telemetry

    def process_telemetry(self, raw_telemetry: Dict[str, Any], persist_db: bool = True) -> Dict[str, Any]:
        """
        Executes the complete ingestion, preprocessing, inference, and response pipeline.
        """
        with self._lock:
            return self._process_telemetry_locked(raw_telemetry, persist_db=persist_db)

    def _process_telemetry_locked(self, raw_telemetry: Dict[str, Any], persist_db: bool = True) -> Dict[str, Any]:
        t0 = time.perf_counter()
        self.stats['total_received'] += 1
        if not isinstance(raw_telemetry, dict):
            self.stats['rejected_inputs'] += 1
            return {"status": "REJECTED", "error": "Expected object"}

        if persist_db and not raw_telemetry.get('is_simulated', False) and not self._db_hydrated:
            self.hydrate_from_db()

        # 1. Validation Stage
        is_valid, validation_msg, cleaned = self.validate_telemetry(raw_telemetry)
        if not is_valid:
            self.stats['rejected_inputs'] += 1
            rejection_record = {
                'status': 'REJECTED',
                'error': validation_msg,
                'machine_id': raw_telemetry.get('machine_id', 'UNKNOWN'),
                'timestamp': raw_telemetry.get('timestamp', datetime.now(timezone.utc).isoformat()),
                'raw_telemetry': raw_telemetry,
                'latency_ms': round((time.perf_counter() - t0) * 1000, 3)
            }
            self.rejection_log.append(rejection_record)
            return rejection_record

        machine_id = cleaned['machine_id']
        sensors = cleaned['sensors']
        timestamp_str = cleaned['timestamp']
        is_simulated = cleaned.get('is_simulated', False)

        inference_result = {}
        status = 'SUCCESS'

        try:
            # 2. Routing to Machine-Specific PM Pipeline
            if 'CFG42' in machine_id or 'CENTRIFUGE' in machine_id:
                # Sulzer CFG-42 Streaming Pipeline (reset history on stale gap)
                stream_key = cleaned.get('stream_key', (machine_id, bool(is_simulated), 'default'))
                cfg_pipe = self.centrifuges[stream_key]
                if cleaned.get('stale_gap'):
                    cfg_pipe.reset()
                obs = {
                    'timestamp': cleaned['timestamp_dt'],
                    'Torque': sensors.get('Torque', 70.0),
                    'Vibration': sensors.get('Vibration', 0.60),
                    'Bearing_Temp_SolidEnd': sensors.get('Bearing_Temp_SolidEnd', 65.0),
                    'Bearing_Temp_LiquidEnd': sensors.get('Bearing_Temp_LiquidEnd', 60.0)
                }
                step_res = cfg_pipe.process_observation(obs)

                if step_res.get('status') == 'REJECTED':
                    status = 'REJECTED'
                    inference_result = step_res
                else:
                    raw_alert = {'High Condition Deviation': 'HIGH', 'Shutdown / Inactive': 'SHUTDOWN'}.get(
                        step_res['monitoring_state'], step_res['monitoring_state'].upper()
                    )
                    step_idx = int(step_res.get('step_index', 0))
                    warm_min_steps = 3
                    warming_up = (step_idx < warm_min_steps and raw_alert == 'NORMAL')
                    effective_alert = 'WARMING_UP' if warming_up else raw_alert
                    inference_result = {
                        'model_type': 'CFG42_HUBER_CAUSAL',
                        'regime': step_res.get('regime', 'Normal_Production'),
                        'alert_state': effective_alert,
                        'warming_up': warming_up,
                        'warm_up_reset': bool(cleaned.get('stale_gap')),
                        'composite_anomaly_score': round(step_res.get('instantaneous_cds', 0.0), 3),
                        'persistence_cds_15m': round(step_res['cds_persist_15m'], 3),
                        'expected_vibration': round(step_res.get('expected_values', {}).get('expected_Vibration', 0.0), 4),
                        'expected_temp_solid': round(step_res.get('expected_values', {}).get('expected_TempSolid', 0.0), 2),
                        'z_scores': step_res.get('z_scores', {}),
                        'step_index': step_idx,
                        'action': (
                            f'Warm-up window ({step_idx}/{warm_min_steps}); nominal status withheld pending continuous baseline.'
                            if warming_up
                            else ('Nominal operation.' if effective_alert == 'NORMAL' else 'Inspect centrifuge vibration and bearing temperature drift.')
                        )
                    }

                    # Persist event
                    if persist_db and not is_simulated:
                        CentrifugeStreamEvent.objects.create(
                            timestamp=cleaned['timestamp_dt'],
                            torque_pct=obs['Torque'],
                            vibration_rms=obs['Vibration'],
                            temp_solid=obs['Bearing_Temp_SolidEnd'],
                            temp_liquid=obs['Bearing_Temp_LiquidEnd'],
                            regime=inference_result['regime'],
                            expected_vibration=inference_result['expected_vibration'],
                            expected_temp_solid=inference_result['expected_temp_solid'],
                            composite_anomaly_score=inference_result['composite_anomaly_score'],
                            alert_state=inference_result['alert_state'],
                            is_anomaly=inference_result['alert_state'] in ['WATCH', 'WARNING', 'HIGH']
                        )

            elif 'ROCK_DRILL' in machine_id or 'RIG' in machine_id:
                # Epiroc Rock Drill 11-Class Classifier (LightGBM)
                features = cleaned.get('features')
                if not features:
                    # Check if raw 50 kHz waveforms are provided in raw_waveforms or sensors (pin, pdmp, po)
                    raw_wf = cleaned.get('raw_waveforms', {})
                    raw_pin = raw_wf.get('pin', sensors.get('pin'))
                    raw_pdmp = raw_wf.get('pdmp', sensors.get('pdmp'))
                    raw_po = raw_wf.get('po', sensors.get('po'))

                    if (isinstance(raw_pin, (list, tuple, np.ndarray)) and len(raw_pin) > 100) or \
                       (isinstance(raw_pdmp, (list, tuple, np.ndarray)) and len(raw_pdmp) > 100) or \
                       (isinstance(raw_po, (list, tuple, np.ndarray)) and len(raw_po) > 100):
                        # Extract canonical 54 features directly from raw 50 kHz waveforms
                        extracted = {}
                        if isinstance(raw_pin, (list, tuple, np.ndarray)) and len(raw_pin) > 0:
                            extracted.update(compute_fast_channel_features(raw_pin, 'pin'))
                        if isinstance(raw_pdmp, (list, tuple, np.ndarray)) and len(raw_pdmp) > 0:
                            extracted.update(compute_fast_channel_features(raw_pdmp, 'pdmp'))
                        if isinstance(raw_po, (list, tuple, np.ndarray)) and len(raw_po) > 0:
                            extracted.update(compute_fast_channel_features(raw_po, 'po'))
                        features = {f: extracted.get(f, 0.0) for f in CANONICAL_54_FEATURES}
                    else:
                        # Synthesize features from sensor dictionary if pre-assembled
                        features = {f: sensors.get(f, 0.0) for f in CANONICAL_54_FEATURES}

                drill_res = classify_rock_drill_cycle(features, machine_id=machine_id)
                inference_result = {
                    'model_type': 'ROCK_DRILL_LIGHTGBM',
                    'predicted_class_id': drill_res['predicted_class_id'],
                    'code': drill_res['code'],
                    'title': drill_res['title'],
                    'alert_level': drill_res['alert_level'],
                    'confidence_pct': drill_res['confidence_pct'],
                    'delta_p': drill_res['delta_p'],
                    'action_plan': drill_res['action_plan'],
                    'top_xai': drill_res.get('top_xai', [])[:4],
                    'probabilities': drill_res.get('probabilities', [])[:3]
                }

                # Persist inference
                if persist_db and not is_simulated:
                    PMInferenceRecord.objects.create(
                        cycle_id=f"LIVE-{machine_id}-{int(time.time()*1000)%100000}",
                        machine_individual=machine_id,
                        predicted_class_id=drill_res['predicted_class_id'],
                        predicted_label=drill_res['title'],
                        confidence=drill_res['confidence_raw'],
                        alert_level=drill_res['alert_level'],
                        subsystem=drill_res['subsystem'],
                        top_xai=drill_res.get('top_xai', []),
                        raw_telemetry=sensors
                    )

            elif 'MOTOR' in machine_id or 'PHM23' in machine_id or 'VIBRATION' in machine_id:
                # IEEE PHM 2023 Electric Motor Vibration CBM Engine
                features = cleaned.get('features', {})
                motor_res = classify_motor_vibration(features)

                # Independent replay records have no longitudinal operating history.
                if not is_simulated and "operating_hours" in cleaned and "amag_rms" in features:
                    from apps.pm.prognostics_service import get_vibration_tracker
                    tracker = get_vibration_tracker(machine_id)
                    tracker.record_observation(
                        operating_hours=float(cleaned["operating_hours"]),
                        p_risk=motor_res["failure_risk_raw"],
                        severity_score=motor_res["predicted_severity"],
                        health_index=motor_res["health_index"],
                        defect_stage=motor_res["defect_stage"],
                        vibration_rms=float(features["amag_rms"]),
                        timestamp=cleaned.get("timestamp")
                    )
                    motor_res["prognostics"] = tracker.compute_prognostic_rul()
                inference_result = motor_res

            else:
                # General machinery telemetry (Secondary fleet)
                inference_result = {
                    'model_type': 'GENERAL_CPS_TELEMETRY',
                    'operational_status': 'UNASSESSED',
                    'action_plan': 'Telemetry only. No compatible diagnostic model.'
                }

            if status == "SUCCESS":
                self.stats['successful_inferences'] += 1
                stream_key = cleaned.get('stream_key')
                if stream_key is not None and cleaned.get('timestamp_dt') is not None:
                    self.prev_timestamps[stream_key] = cleaned['timestamp_dt']
            else:
                self.stats['rejected_inputs'] += 1

        except Exception as ex:
            status = 'ERROR'
            self.stats['inference_errors'] += 1
            inference_result = {'error': str(ex)}

        latency_ms = round((time.perf_counter() - t0) * 1000, 3)
        self.stats['last_latency_ms'] = latency_ms
        n = self.stats['successful_inferences']
        self.stats['avg_latency_ms'] = round((self.stats['avg_latency_ms'] * (n - 1) + latency_ms) / n, 2) if n > 0 and status == 'SUCCESS' else self.stats['avg_latency_ms']

        ground_truth = cleaned.get('ground_truth')
        dataset_source = cleaned.get('dataset_source')
        transparency = None

        if isinstance(ground_truth, dict) and ground_truth and status == "SUCCESS":
            gt_state = str(ground_truth.get('state', 'UNKNOWN')).upper()
            gt_fault = str(ground_truth.get('fault_name', '')).upper()

            pred_state = 'NORMAL'
            pred_code = 'NOMINAL'
            conf_pct = None

            if 'CFG42' in machine_id or 'CENTRIFUGE' in machine_id:
                pred_state = str(inference_result.get('alert_state', 'NORMAL')).upper()
                pred_code = str(inference_result.get('regime', 'Normal_Production')).upper()
                conf_pct = None
            elif 'ROCK_DRILL' in machine_id or 'RIG' in machine_id:
                pred_state = str(inference_result.get('alert_level', 'NORMAL')).upper()
                pred_code = str(inference_result.get('code', 'NF_NoFault')).upper()
                conf_pct = inference_result.get('confidence_pct')
            elif 'MOTOR' in machine_id or 'PHM23' in machine_id:
                pred_state = str(inference_result.get('status', 'NORMAL')).upper()
                pred_code = str(inference_result.get('action_tier', 'TIER-1: NORMAL RUN')).upper()
            else:
                pred_state = pred_code = 'UNASSESSED'

            # Determine match (State alignment: both normal or both anomalous)
            state_match = pred_state == gt_state

            transparency = {
                'has_ground_truth': True,
                'ground_truth': ground_truth,
                'dataset_source': dataset_source,
                'predicted_state': pred_state,
                'predicted_code': pred_code,
                'prediction_match': state_match,
                'match_type': 'MATCH' if state_match else 'DISCREPANCY',
                'confidence_pct': round(conf_pct, 1) if conf_pct is not None else None,
                'latency_ms': latency_ms
            }

        response_payload = {
            'status': status,
            'machine_id': machine_id,
            'timestamp': timestamp_str,
            'is_simulated': is_simulated,
            'stale_gap': cleaned.get('stale_gap', False),
            'gap_seconds': cleaned.get('gap_seconds'),
            'sensors': sensors,
            'ground_truth': ground_truth,
            'transparency': transparency,
            'inference': inference_result,
            'latency_ms': latency_ms
        }

        self.processed_history.append(response_payload)
        return response_payload

    def get_latest_telemetry(self) -> Optional[Dict[str, Any]]:
        """Return the latest processed telemetry record."""
        with self._lock:
            return self.processed_history[-1] if len(self.processed_history) > 0 else None

    def get_recent_records(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Return recent processed telemetry records."""
        with self._lock:
            return list(self.processed_history)[-limit:]

    def get_rejection_log(self, limit: int = 25) -> List[Dict[str, Any]]:
        """Return recent rejected telemetry submissions."""
        with self._lock:
            return list(self.rejection_log)[-limit:]

    def get_pipeline_stats(self) -> Dict[str, Any]:
        """Return pipeline processing statistics."""
        with self._lock:
            return dict(self.stats)


# Global singleton pipeline instance
_GLOBAL_PIPELINE = TelemetryPipeline()

def get_telemetry_pipeline() -> TelemetryPipeline:
    """Access the singleton telemetry pipeline coordinator."""
    global _GLOBAL_PIPELINE
    return _GLOBAL_PIPELINE
