"""
CFG-42 Predictive Maintenance V1.5 - Causal Streaming Inference Pipeline
========================================================================
Asset: Sulzer CFG-42 Industrial Centrifuge (Arab Potash Company, Safi, Jordan)
Module: PM V1.5 (Continuous Condition Monitoring & Anomaly Detection)

This module provides the production-oriented streaming inference implementation
that processes one telemetry observation at a time in strict chronological order.

Guarantees:
1. Zero Future Lookahead (strictly causal).
2. Pure O(1) time and memory per observation.
3. Observation-by-observation equivalence with the frozen batch dataset.
4. Robust input validation and fault containment.
"""

import math
from collections import deque
from typing import Dict, Any, Optional, Tuple
from datetime import datetime

from src.pm.cfg42_constants import (
    PERSISTENCE_WINDOW_MINUTES,
    MIN_PERIODS_WARMUP,
    REGIME_SHUTDOWN_TORQUE_MAX,
    REGIME_SHUTDOWN_VIBE_MAX,
    REGIME_IDLE_TORQUE_MAX,
    REGIME_LOW_LOAD_TORQUE_MAX,
    REGIME_NORMAL_TORQUE_MAX,
    HUBER_MODELS,
    REGIME_Z_PARAMS,
    DTEMP_DELTA_PARAMS,
    WEIGHT_VIBRATION,
    WEIGHT_TEMP_SOLID,
    WEIGHT_DTEMP_DELTA,
    THRESHOLD_NORMAL_MAX,
    THRESHOLD_WATCH_MAX,
    THRESHOLD_WARNING_MAX,
    STATE_SHUTDOWN,
    STATE_NORMAL,
    STATE_WATCH,
    STATE_WARNING,
    STATE_HIGH,
    SENSOR_BOUNDS
)


class CFG42StreamingPipeline:
    """
    Causal streaming condition-monitoring pipeline for Sulzer CFG-42 centrifuge.
    """

    def __init__(self, buffer_size: int = PERSISTENCE_WINDOW_MINUTES):
        self.buffer_size = buffer_size
        self.buffer_15m: deque = deque(maxlen=self.buffer_size)
        self.prev_temp_delta: Optional[float] = None
        self.prev_timestamp: Optional[datetime] = None
        self.step_count: int = 0

    def reset(self) -> None:
        """Reset internal streaming state (useful for simulated restarts or cold starts)."""
        self.buffer_15m.clear()
        self.prev_temp_delta = None
        self.prev_timestamp = None
        self.step_count = 0

    def validate_input(self, obs: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        """
        Validate input telemetry dictionary.
        Returns (is_valid, error_message).
        """
        required_keys = ['Torque', 'Vibration', 'Bearing_Temp_SolidEnd', 'Bearing_Temp_LiquidEnd']
        for k in required_keys:
            if k not in obs:
                return False, f"Missing required telemetry key: {k}"
            val = obs[k]
            if val is None:
                return False, f"Null value in telemetry key: {k}"
            if isinstance(val, (int, float)):
                if math.isnan(val):
                    return False, f"NaN value in telemetry key: {k}"
                if math.isinf(val):
                    return False, f"Infinite value in telemetry key: {k}"
                # Bounds check
                bounds = SENSOR_BOUNDS.get(k)
                if bounds:
                    if val < bounds['min'] or val > bounds['max']:
                        return False, f"Physical bounds violation in {k}: {val} not in [{bounds['min']}, {bounds['max']}]"
            else:
                return False, f"Non-numeric telemetry value in key: {k} (type={type(val)})"

        # Timestamp monotonicity check if provided
        ts = obs.get('Date') or obs.get('timestamp')
        if ts is not None:
            if isinstance(ts, str):
                try:
                    ts_dt = datetime.fromisoformat(ts)
                except ValueError:
                    ts_dt = None
            elif isinstance(ts, datetime):
                ts_dt = ts
            else:
                ts_dt = None

            if ts_dt and self.prev_timestamp:
                if ts_dt < self.prev_timestamp:
                    return False, f"Out-of-order timestamp: current={ts_dt} < prev={self.prev_timestamp}"
                if ts_dt == self.prev_timestamp:
                    return False, f"Duplicate timestamp: {ts_dt}"

        return True, None

    def process_observation(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process a single observation causally.
        Returns a complete condition monitoring and attribution payload.
        """
        # 1. Validation
        is_valid, err_msg = self.validate_input(obs)
        if not is_valid:
            return {
                'status': 'REJECTED',
                'error': err_msg,
                'timestamp': obs.get('Date') or obs.get('timestamp'),
                'step_index': self.step_count
            }

        # Extract values
        torque = float(obs['Torque'])
        vibe = float(obs['Vibration'])
        ts = float(obs['Bearing_Temp_SolidEnd'])
        tl = float(obs['Bearing_Temp_LiquidEnd'])
        ts_record = obs.get('Date') or obs.get('timestamp')

        # 2. Operating Regime Classification (Strict Priority Logic)
        if torque < REGIME_SHUTDOWN_TORQUE_MAX and vibe < REGIME_SHUTDOWN_VIBE_MAX:
            regime = 'Shutdown'
        elif torque < REGIME_IDLE_TORQUE_MAX:
            regime = 'Idle_Startup'
        elif torque < REGIME_LOW_LOAD_TORQUE_MAX:
            regime = 'Low_Load'
        elif torque < REGIME_NORMAL_TORQUE_MAX:
            regime = 'Normal_Production'
        else:
            regime = 'Heavy_Load'

        # 3. Expected-Value Huber Regression
        exp_v = HUBER_MODELS['expected_Vibration']['slope'] * torque + HUBER_MODELS['expected_Vibration']['intercept']
        exp_ts = HUBER_MODELS['expected_TempSolid']['slope'] * torque + HUBER_MODELS['expected_TempSolid']['intercept']
        exp_tl = HUBER_MODELS['expected_TempLiquid']['slope'] * torque + HUBER_MODELS['expected_TempLiquid']['intercept']

        # 4. Residual Extraction
        res_v = vibe - exp_v
        res_ts = ts - exp_ts
        res_tl = tl - exp_tl

        # 5. Differential Thermal Drift (Causal 1-step delta)
        temp_delta = ts - tl
        if self.prev_temp_delta is None:
            dtemp_delta = 0.0
        else:
            dtemp_delta = temp_delta - self.prev_temp_delta
        self.prev_temp_delta = temp_delta

        # 6. Regime-Aware Standardized Deviations (Z-scores)
        z_dt = (dtemp_delta - DTEMP_DELTA_PARAMS['median']) / DTEMP_DELTA_PARAMS['scale']

        if regime == 'Shutdown':
            z_v = 0.0
            z_ts = 0.0
            cds = 0.0
        elif regime == 'Idle_Startup':
            params_v = REGIME_Z_PARAMS['Idle_Startup']['Vibration']
            params_ts = REGIME_Z_PARAMS['Idle_Startup']['Bearing_Temp_SolidEnd']
            z_v = (vibe - params_v['median']) / params_v['scale']
            z_ts = (ts - params_ts['median']) / params_ts['scale']
            cds = math.sqrt(WEIGHT_VIBRATION * (z_v ** 2) + WEIGHT_TEMP_SOLID * (z_ts ** 2) + WEIGHT_DTEMP_DELTA * (z_dt ** 2))
        elif regime in ('Low_Load', 'Normal_Production', 'Heavy_Load'):
            params_v = REGIME_Z_PARAMS[regime]['Vibration_Residual']
            params_ts = REGIME_Z_PARAMS[regime]['TempSolid_Residual']
            z_v = (res_v - params_v['median']) / params_v['scale']
            z_ts = (res_ts - params_ts['median']) / params_ts['scale']
            cds = math.sqrt(WEIGHT_VIBRATION * (z_v ** 2) + WEIGHT_TEMP_SOLID * (z_ts ** 2) + WEIGHT_DTEMP_DELTA * (z_dt ** 2))
        else:
            # Fallback
            z_v = 0.0
            z_ts = 0.0
            cds = 0.0

        # 7. Causal 15-minute Persistence Buffer Update
        self.buffer_15m.append(cds)
        cds_15m = sum(self.buffer_15m) / len(self.buffer_15m)

        # 8. Operational Monitoring State Assignment
        if regime == 'Shutdown':
            monitoring_state = STATE_SHUTDOWN
        elif cds_15m < THRESHOLD_NORMAL_MAX:
            monitoring_state = STATE_NORMAL
        elif cds_15m < THRESHOLD_WATCH_MAX:
            monitoring_state = STATE_WATCH
        elif cds_15m < THRESHOLD_WARNING_MAX:
            monitoring_state = STATE_WARNING
        else:
            monitoring_state = STATE_HIGH

        # 9. Exact Additive Component Attribution
        if cds == 0.0:
            contr_v = 0.0
            contr_ts = 0.0
            contr_dt = 0.0
            share_v = 0.0
            share_ts = 0.0
            share_dt = 0.0
        else:
            cds_sq = cds ** 2
            share_v = (WEIGHT_VIBRATION * (z_v ** 2)) / cds_sq
            share_ts = (WEIGHT_TEMP_SOLID * (z_ts ** 2)) / cds_sq
            share_dt = (WEIGHT_DTEMP_DELTA * (z_dt ** 2)) / cds_sq

            contr_v = share_v * cds
            contr_ts = share_ts * cds
            contr_dt = share_dt * cds

        # Update stream tracking
        self.step_count += 1
        if isinstance(ts_record, datetime):
            self.prev_timestamp = ts_record
        elif isinstance(ts_record, str):
            try:
                self.prev_timestamp = datetime.fromisoformat(ts_record)
            except ValueError:
                pass

        # 10. Construct Clean Output Schema
        return {
            'status': 'VALID',
            'step_index': self.step_count,
            'timestamp': ts_record,
            'regime': regime,
            'expected_values': {
                'expected_Vibration': exp_v,
                'expected_TempSolid': exp_ts,
                'expected_TempLiquid': exp_tl
            },
            'residuals': {
                'Vibration_Residual': res_v,
                'TempSolid_Residual': res_ts,
                'TempLiquid_Residual': res_tl
            },
            'z_scores': {
                'Vibe_Regime_ZScore': z_v,
                'TempSolid_Regime_ZScore': z_ts,
                'dTemp_Delta_ZScore': z_dt
            },
            'instantaneous_cds': cds,
            'cds_persist_15m': cds_15m,
            'monitoring_state': monitoring_state,
            'buffer_length': len(self.buffer_15m),
            'attribution': {
                'contributions': {
                    'vibration': contr_v,
                    'solid_bearing_temp': contr_ts,
                    'differential_thermal_rate': contr_dt
                },
                'shares_pct': {
                    'vibration': share_v * 100.0,
                    'solid_bearing_temp': share_ts * 100.0,
                    'differential_thermal_rate': share_dt * 100.0
                }
            }
        }
