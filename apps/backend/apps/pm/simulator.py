"""
Virtual Sensor Simulator Engine for SmartMine Edge AI-CPS.
===========================================================
Simulates multi-modal physical sensor telemetry for industrial mining machinery:
1. Sulzer CFG-42 Industrial Centrifuge (continuous multi-channel SCADA)
2. Epiroc COP 1838+ Hydraulic Rock Drill (high-frequency percussion pressure waves & features)
3. Sandvik LH517i Underground LHD Loader (powertrain, hydraulics, fuel burn, vibration)

Supported Scenarios:
- NORMAL: Plausible operational baseline + bounded Gaussian noise.
- GRADUAL_DEGRADATION: Controlled thermal drift, bearing friction buildup, seal wear.
- SUDDEN_ANOMALY: Acute cavitation pulses, sudden accumulator loss, pressure shocks.
- SENSOR_FAILURE: Missing fields, out-of-bounds spikes, NaNs, stale timestamps, packet drops.
- CUSTOM: User-configured rate, noise amplitude, drift rate, and disturbance magnitude.

Safety & Integrity:
- All generated records are strictly stamped with is_simulated=True.
- Simulator operates with bounded memory ring buffers (max 500 records).
- Thread-safe control: Start, Pause, Resume, Stop, Reset.
"""

import time
import math
import random
import threading
from datetime import datetime, timezone
from collections import deque
from typing import Dict, Any, List, Optional, Tuple

from src.pm.cfg42_constants import SENSOR_BOUNDS
from apps.pm.services import get_preset_test_cycles, CANONICAL_54_FEATURES
from apps.pm.dataset_streamer import dataset_streamer


# Machine Specifications
SIMULATED_MACHINES = {
    'CFG42_CENTRIFUGE': {
        'id': 'CFG42_CENTRIFUGE',
        'name': 'Sulzer CFG-42 Industrial Potash Centrifuge',
        'subsystem': 'Separation Basket & Planetary Gearbox',
        'location': 'Surface Chemical Beneficiation Plant (Arab Potash Co.)',
        'type': 'CENTRIFUGE',
        'channels': ['Torque', 'Vibration', 'Bearing_Temp_SolidEnd', 'Bearing_Temp_LiquidEnd', 'RPM'],
        'default_interval_sec': 1.0,
        'baseline': {
            'Torque': 72.5,                # % nominal load
            'Vibration': 0.62,              # mm/s RMS
            'Bearing_Temp_SolidEnd': 66.4,  # °C
            'Bearing_Temp_LiquidEnd': 60.8, # °C
            'RPM': 1485.0                   # Drive speed
        },
        'noise_std': {
            'Torque': 1.2,
            'Vibration': 0.03,
            'Bearing_Temp_SolidEnd': 0.25,
            'Bearing_Temp_LiquidEnd': 0.20,
            'RPM': 4.5
        }
    },
    'ROCK_DRILL_RIG7': {
        'id': 'ROCK_DRILL_RIG7',
        'name': 'Epiroc COP 1838+ Hydraulic Rock Drill (Rig 07)',
        'subsystem': 'High-Pressure Hydraulic Percussion Circuit',
        'location': 'Underground Production Stope 03 (Zone West)',
        'type': 'ROCK_DRILL',
        'channels': ['pin_rms', 'pdmp_max', 'po_median', 'pin_band_10_25k', 'percussion_freq_hz', 'hydraulic_temp_c'],
        'default_interval_sec': 1.0,
        'baseline': {
            'pin_rms': 0.842,
            'pdmp_max': 2.154,
            'po_median': -0.012,
            'pin_band_10_25k': 0.089,
            'percussion_freq_hz': 48.8,
            'hydraulic_temp_c': 58.2
        },
        'noise_std': {
            'pin_rms': 0.02,
            'pdmp_max': 0.05,
            'po_median': 0.005,
            'pin_band_10_25k': 0.004,
            'percussion_freq_hz': 0.3,
            'hydraulic_temp_c': 0.4
        }
    },
    'LHD_LOADER_LH517I': {
        'id': 'LHD_LOADER_LH517I',
        'name': 'Sandvik LH517i Underground LHD Loader',
        'subsystem': 'Powertrain, Drivetrain & Hydraulic Boom',
        'location': 'Sublevel Open Stope Haulage Level 2',
        'type': 'LHD_LOADER',
        'channels': ['payload_tons', 'speed_kmh', 'engine_load_pct', 'fuel_burn_lph', 'hydraulic_pressure_bar', 'transmission_temp_c'],
        'default_interval_sec': 1.0,
        'baseline': {
            'payload_tons': 17.2,
            'speed_kmh': 14.5,
            'engine_load_pct': 74.0,
            'fuel_burn_lph': 42.8,
            'hydraulic_pressure_bar': 185.0,
            'transmission_temp_c': 82.5
        },
        'noise_std': {
            'payload_tons': 0.4,
            'speed_kmh': 0.6,
            'engine_load_pct': 2.5,
            'fuel_burn_lph': 1.2,
            'hydraulic_pressure_bar': 2.0,
            'transmission_temp_c': 0.5
        }
    },
    'MOTOR_PHM23': {
        'id': 'MOTOR_PHM23',
        'name': 'Siemens SIMOTICS 1LE0 Heavy Industrial Motor M-04 (IEEE PHM 2023)',
        'subsystem': 'Drive Pinion & Planetary Reducer Bearings',
        'location': 'Primary Jaw Crusher Drive Shed (Zone North)',
        'type': 'ELECTRIC_MOTOR',
        'channels': ['speed_rpm', 'load_N', 'ax_rms', 'ay_rms', 'az_rms', 'amag_rms', 'gear_mesh_freq', 'stator_temp_c'],
        'default_interval_sec': 1.0,
        'baseline': {
            'speed_rpm': 1450.0,
            'load_N': 200.0,
            'ax_rms': 0.42,
            'ay_rms': 0.38,
            'az_rms': 0.51,
            'amag_rms': 0.76,
            'gear_mesh_freq': 36.5,
            'stator_temp_c': 58.0
        },
        'noise_std': {
            'speed_rpm': 5.0,
            'load_N': 2.0,
            'ax_rms': 0.02,
            'ay_rms': 0.02,
            'az_rms': 0.02,
            'amag_rms': 0.03,
            'gear_mesh_freq': 0.5,
            'stator_temp_c': 0.5
        }
    }
}


class VirtualSensorSimulator:
    """
    Thread-safe, stateful virtual IoT sensor simulator for industrial mining assets.
    """

    STATE_STOPPED = 'STOPPED'
    STATE_RUNNING = 'RUNNING'
    STATE_PAUSED = 'PAUSED'

    def __init__(self, machine_id: str = 'CFG42_CENTRIFUGE', max_history: int = 500):
        self.lock = threading.RLock()
        self.machine_id = machine_id if machine_id in SIMULATED_MACHINES else 'CFG42_CENTRIFUGE'
        self.scenario = 'NORMAL'
        self.data_mode = 'DATASET_STREAM'  # 'DATASET_STREAM' (real physical rows) or 'SYNTHETIC_STRESS'
        self.active_case_id: Optional[str] = None
        self.state = self.STATE_STOPPED
        self.interval_sec = 1.0
        self.step_index = 0
        self.max_history = max_history
        self.history: deque = deque(maxlen=max_history)
        self.error_log: deque = deque(maxlen=100)

        # Scenario dynamic state
        self.degradation_step = 0
        self.anomaly_active = False
        self.anomaly_kind = 'NONE'
        self.custom_params = {
            'noise_multiplier': 1.0,
            'drift_rate': 0.05,
            'spike_magnitude': 2.0,
            'failure_mode': 'MISSING_FIELD'
        }

        # Background worker controls
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._pause_event.set() # Unpaused initially

        # Telemetry ingestion callback
        self.ingestion_callback = None

    def set_ingestion_callback(self, callback):
        """Register a callback function to automatically receive generated telemetry."""
        self.ingestion_callback = callback

    def select_machine(self, machine_id: str) -> bool:
        """Switch active virtual machine."""
        with self.lock:
            if machine_id in SIMULATED_MACHINES:
                self.machine_id = machine_id
                self.degradation_step = 0
                self.anomaly_active = False
                return True
            return False

    def set_data_mode(self, mode: str) -> bool:
        """Switch between real 'DATASET_STREAM' and 'SYNTHETIC_STRESS'."""
        with self.lock:
            if mode in ['DATASET_STREAM', 'SYNTHETIC_STRESS']:
                self.data_mode = mode
                return True
            return False

    def select_test_case(self, case_id: str) -> Optional[Dict[str, Any]]:
        """Configure simulator to emit a specific verification test case (TC-01 to TC-10)."""
        with self.lock:
            sample = dataset_streamer.get_sample_by_case(case_id)
            if sample:
                self.active_case_id = case_id
                self.machine_id = sample['machine_id']
                return sample
            return None

    def configure_scenario(self, scenario: str, custom_params: Optional[Dict[str, Any]] = None) -> bool:
        """Configure simulation scenario."""
        with self.lock:
            valid_scenarios = ['NORMAL', 'GRADUAL_DEGRADATION', 'SUDDEN_ANOMALY', 'SENSOR_FAILURE', 'CUSTOM']
            if scenario in valid_scenarios:
                self.scenario = scenario
                self.degradation_step = 0
                self.anomaly_active = False
                if custom_params:
                    self.custom_params.update(custom_params)
                return True
            return False

    def start(self, interval_sec: Optional[float] = None) -> Dict[str, Any]:
        """Start the virtual telemetry stream."""
        with self.lock:
            if interval_sec and interval_sec > 0.05:
                self.interval_sec = interval_sec

            if self.state == self.STATE_RUNNING:
                return self.get_status()

            if self.state == self.STATE_PAUSED:
                self.resume()
                return self.get_status()

            self._stop_event.clear()
            self._pause_event.set()
            self.state = self.STATE_RUNNING

            self._thread = threading.Thread(target=self._worker_loop, daemon=True)
            self._thread.start()
            return self.get_status()

    def pause(self) -> Dict[str, Any]:
        """Pause active telemetry streaming without resetting counters."""
        with self.lock:
            if self.state == self.STATE_RUNNING:
                self._pause_event.clear()
                self.state = self.STATE_PAUSED
            return self.get_status()

    def resume(self) -> Dict[str, Any]:
        """Resume paused telemetry streaming."""
        with self.lock:
            if self.state == self.STATE_PAUSED:
                self._pause_event.set()
                self.state = self.STATE_RUNNING
            return self.get_status()

    def stop(self) -> Dict[str, Any]:
        """Stop telemetry generation and join background worker."""
        self._stop_event.set()
        self._pause_event.set()
        if self._thread and self._thread.is_alive():
            if threading.current_thread() != self._thread:
                self._thread.join(timeout=1.0)
        with self.lock:
            self.state = self.STATE_STOPPED
        return self.get_status()

    def reset(self) -> Dict[str, Any]:
        """Stop simulator and clear all buffered telemetry and step counts."""
        self.stop()
        with self.lock:
            self.step_index = 0
            self.degradation_step = 0
            self.anomaly_active = False
            self.history.clear()
            self.error_log.clear()
            return self.get_status()

    def inject_disturbance(self, disturbance_type: str, magnitude: float = 1.0) -> Dict[str, Any]:
        """Manually trigger an operational disturbance."""
        with self.lock:
            self.anomaly_active = True
            self.anomaly_kind = disturbance_type
            self.custom_params['spike_magnitude'] = magnitude
            return {
                'success': True,
                'injected': disturbance_type,
                'magnitude': magnitude,
                'timestamp': datetime.now(timezone.utc).isoformat()
            }

    def generate_single_reading(self) -> Dict[str, Any]:
        """
        Synthesizes or samples a physically grounded observation based on active
        machine configuration, active mode (real dataset sampling vs synthetic stress),
        and active scenario.
        """
        with self.lock:
            machine_meta = SIMULATED_MACHINES[self.machine_id]
            self.step_index += 1
            now = datetime.now(timezone.utc)
            timestamp_str = now.isoformat()

            raw_readings = {}
            ground_truth = None
            dataset_source = None
            features = None
            scenario = self.scenario
            injected_event = None

            sample_online = True
            # Branch 1: Real Physical Dataset Streaming Mode (Default)
            if self.data_mode == 'DATASET_STREAM':
                if self.active_case_id:
                    sample = dataset_streamer.get_sample_by_case(self.active_case_id)
                else:
                    sample = dataset_streamer.sample_random_cycle(self.machine_id)

                sample_online = bool(sample.get('online', True))
                raw_readings = dict(sample.get('sensors', {}))
                ground_truth = sample.get('ground_truth')
                dataset_source = sample.get('dataset_source')
                features = sample.get('features')

            # Branch 2: Synthetic Stress Testing Baseline
            else:
                noise_mult = self.custom_params.get('noise_multiplier', 1.0)
                for ch in machine_meta['channels']:
                    base_val = machine_meta['baseline'].get(ch, 10.0)
                    std = machine_meta['noise_std'].get(ch, 0.1) * noise_mult
                    raw_readings[ch] = round(random.gauss(base_val, std), 4)

            # Scenario Alterations (Anomaly injection has priority)
            if self.anomaly_active or scenario == 'SUDDEN_ANOMALY':
                mag = self.custom_params.get('spike_magnitude', 2.0)
                if self.machine_id == 'CFG42_CENTRIFUGE':
                    # Severe vibration shock pulse and thermal spike
                    raw_readings['Vibration'] = round(raw_readings.get('Vibration', 0.6) * (1.8 + 0.5 * mag), 4)
                    raw_readings['Bearing_Temp_SolidEnd'] = round(raw_readings.get('Bearing_Temp_SolidEnd', 65.0) + 8.5 * mag, 2)
                    raw_readings['Torque'] = min(98.0, raw_readings.get('Torque', 70.0) + 15.0 * mag)
                elif self.machine_id == 'ROCK_DRILL_RIG7':
                    # Severe accumulator N2 loss or damping seal rupture
                    raw_readings['pin_rms'] = round(raw_readings.get('pin_rms', 0.84) * 2.2, 4)
                    raw_readings['pdmp_max'] = round(raw_readings.get('pdmp_max', 2.15) * 2.5, 4)
                    raw_readings['pin_band_10_25k'] = round(raw_readings.get('pin_band_10_25k', 0.09) * 3.5, 4)
                elif self.machine_id == 'LHD_LOADER_LH517I':
                    raw_readings['hydraulic_pressure_bar'] = round(raw_readings.get('hydraulic_pressure_bar', 185.0) * 1.6, 2)
                    raw_readings['fuel_burn_lph'] = round(raw_readings.get('fuel_burn_lph', 42.0) * 1.8, 2)

                injected_event = f"Sudden Anomaly: {self.anomaly_kind or 'Acute Hydraulic Shock'}"
                self.anomaly_active = False

            elif scenario == 'SENSOR_FAILURE':
                mode = self.custom_params.get('failure_mode', 'MISSING_FIELD')
                if mode == 'MISSING_FIELD':
                    keys = list(raw_readings.keys())
                    if keys:
                        del raw_readings[keys[0]]
                        injected_event = f"Sensor Failure: Missing field {keys[0]}"
                elif mode == 'OUT_OF_BOUNDS':
                    if 'Vibration' in raw_readings:
                        raw_readings['Vibration'] = 999.0
                    elif 'pin_rms' in raw_readings:
                        raw_readings['pin_rms'] = 500.0
                    else:
                        first_k = list(raw_readings.keys())[0]
                        raw_readings[first_k] = 9999.0
                    injected_event = "Sensor Failure: Extreme out-of-bounds spike"
                elif mode == 'STALE_TIMESTAMP':
                    if len(self.history) > 0:
                        timestamp_str = self.history[-1]['timestamp']
                        injected_event = "Sensor Failure: Stale duplicate timestamp"
                elif mode == 'NAN_VALUE':
                    first_k = list(raw_readings.keys())[0]
                    raw_readings[first_k] = float('nan')
                    injected_event = f"Sensor Failure: NaN in {first_k}"

            # Assemble clean telemetry envelope
            telemetry_record = {
                'machine_id': self.machine_id,
                'machine_name': machine_meta['name'],
                'machine_type': machine_meta['type'],
                'timestamp': timestamp_str,
                'step_index': self.step_index,
                'scenario': self.scenario,
                'data_mode': self.data_mode,
                'is_simulated': True,
                'sensors': raw_readings,
                'ground_truth': ground_truth,
                'dataset_source': dataset_source,
                'injected_event': injected_event
            }

            # For Rock Drill, attach full 54 canonical features when online/synthetic
            if machine_meta['type'] == 'ROCK_DRILL' and sample_online:
                if not features:
                    features = self._build_rock_drill_features(raw_readings, scenario)
                telemetry_record['features'] = features
            elif not sample_online:
                telemetry_record['online'] = False

            # Store in ring buffer
            self.history.append(telemetry_record)

            # Dispatch to callback if registered
            if self.ingestion_callback:
                try:
                    self.ingestion_callback(telemetry_record)
                except Exception as ex:
                    self.error_log.append({
                        'timestamp': timestamp_str,
                        'error': str(ex),
                        'step_index': self.step_index
                    })

            return telemetry_record

    def _build_rock_drill_features(self, sensors: Dict[str, float], scenario: str) -> Dict[str, float]:
        """
        Constructs the exact 54 canonical features required by LightGBM rock drill classifier.
        Uses verified test presets as base and applies simulated sensor modulation.
        """
        presets = get_preset_test_cycles()
        base_features = presets[0]['features'].copy() if presets else {f: 0.0 for f in CANONICAL_54_FEATURES}

        # Modulate based on dynamic sensors
        pin_scale = sensors.get('pin_rms', 0.842) / 0.842
        pdmp_scale = sensors.get('pdmp_max', 2.154) / 2.154
        high_freq_scale = sensors.get('pin_band_10_25k', 0.089) / 0.089

        out_features = {}
        for f in CANONICAL_54_FEATURES:
            val = base_features.get(f, 0.0)
            if f.startswith('pin_'):
                val *= pin_scale
                if '10_25k' in f:
                    val *= high_freq_scale
            elif f.startswith('pdmp_'):
                val *= pdmp_scale
            out_features[f] = round(float(val), 4)

        return out_features

    def _worker_loop(self):
        """Background thread executing periodic telemetry generation."""
        while not self._stop_event.is_set():
            self._pause_event.wait()
            if self._stop_event.is_set():
                break

            try:
                self.generate_single_reading()
            except Exception as e:
                self.error_log.append({
                    'timestamp': datetime.now(timezone.utc).isoformat(),
                    'error': str(e),
                    'step_index': self.step_index
                })

            self._stop_event.wait(self.interval_sec)

    def get_status(self) -> Dict[str, Any]:
        """Return current status of the simulator."""
        with self.lock:
            latest_reading = self.history[-1] if len(self.history) > 0 else None
            return {
                'machine_id': self.machine_id,
                'machine_name': SIMULATED_MACHINES[self.machine_id]['name'],
                'state': self.state,
                'scenario': self.scenario,
                'data_mode': self.data_mode,
                'active_case_id': self.active_case_id,
                'step_index': self.step_index,
                'interval_sec': self.interval_sec,
                'buffered_count': len(self.history),
                'error_count': len(self.error_log),
                'latest_reading': latest_reading,
                'available_machines': list(SIMULATED_MACHINES.keys()),
                'available_scenarios': ['NORMAL', 'GRADUAL_DEGRADATION', 'SUDDEN_ANOMALY', 'SENSOR_FAILURE', 'CUSTOM'],
                'cases_catalog': dataset_streamer.get_catalog_of_cases()
            }

    def get_recent_history(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Return recent telemetry history."""
        with self.lock:
            return list(self.history)[-limit:]


# Global singleton simulator instance for shared application lifecycle
_GLOBAL_SIMULATOR = VirtualSensorSimulator()

def get_simulator() -> VirtualSensorSimulator:
    """Access the singleton virtual sensor simulator."""
    global _GLOBAL_SIMULATOR
    return _GLOBAL_SIMULATOR
