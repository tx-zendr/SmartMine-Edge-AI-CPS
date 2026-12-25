"""
CFG-42 Predictive Maintenance V1.5 - Frozen Deployment Constants
===============================================================
Asset: Sulzer CFG-42 Industrial Centrifuge (Arab Potash Company, Safi, Jordan)
Module: PM V1.5 (Continuous Condition Monitoring & Anomaly Detection)

IMPORTANT: These constants represent the frozen PM V1.5 methodology.
Do NOT modify or retune these parameters.
"""

from typing import Dict, Any

# ==============================================================================
# 1. TELEMETRY & SAMPLING METADATA
# ==============================================================================
SAMPLING_INTERVAL_SECONDS = 60
PERSISTENCE_WINDOW_MINUTES = 15
MIN_PERIODS_WARMUP = 1

# ==============================================================================
# 2. OPERATING REGIME THRESHOLDS (Strict Priority Logic)
# ==============================================================================
REGIME_SHUTDOWN_TORQUE_MAX = 5.0      # Torque < 5.0 %
REGIME_SHUTDOWN_VIBE_MAX = 1.0        # AND Vibration < 1.0 mm/s
REGIME_IDLE_TORQUE_MAX = 25.0         # Torque < 25.0 %
REGIME_LOW_LOAD_TORQUE_MAX = 60.0     # Torque < 60.0 %
REGIME_NORMAL_TORQUE_MAX = 85.0       # Torque < 85.0 %
# Torque >= 85.0 % is Heavy_Load

REGIMES = [
    'Shutdown',
    'Idle_Startup',
    'Low_Load',
    'Normal_Production',
    'Heavy_Load'
]

# ==============================================================================
# 3. PRE-FITTED HUBER EXPECTED-VALUE BASELINE MODELS (Fitted on Train Split)
# ==============================================================================
# Model formula: expected_y = slope * Torque + intercept
HUBER_MODELS: Dict[str, Dict[str, float]] = {
    'expected_Vibration': {
        'slope': 0.067648314749,
        'intercept': 0.115533424075,
        'units': 'mm/s RMS'
    },
    'expected_TempSolid': {
        'slope': 0.054879112077,
        'intercept': 62.454454508107,
        'units': 'deg C'
    },
    'expected_TempLiquid': {
        'slope': 0.006375778092,
        'intercept': 60.489337874167,
        'units': 'deg C'
    }
}

# ==============================================================================
# 4. REGIME-AWARE STANDARDIZATION PARAMETERS (Median & Normal-Consistent MAD)
# ==============================================================================
# Formula: Z = (Value - Median) / MAD_scale
# Normal_Production, Heavy_Load, Low_Load apply to Residuals.
# Idle_Startup applies directly to raw telemetry.
# Shutdown sets Z-scores to 0.0.
REGIME_Z_PARAMS: Dict[str, Dict[str, Dict[str, float]]] = {
    'Normal_Production': {
        'Vibration_Residual': {'median': 2.048884373464, 'scale': 2.123135161643},
        'TempSolid_Residual': {'median': 0.281501523685, 'scale': 7.052450876186}
    },
    'Heavy_Load': {
        'Vibration_Residual': {'median': 1.809286325145, 'scale': 0.788542025075},
        'TempSolid_Residual': {'median': 1.620642892323, 'scale': 5.332178208184}
    },
    'Low_Load': {
        'Vibration_Residual': {'median': -3.249693408807, 'scale': 0.886993260965},
        'TempSolid_Residual': {'median': -1.773932113410, 'scale': 5.564422839918}
    },
    'Idle_Startup': {
        'Vibration': {'median': 7.405813598633, 'scale': 2.465457066193},
        'Bearing_Temp_SolidEnd': {'median': 62.844534556071, 'scale': 7.129946904755}
    }
}

# Differential thermal rate normalization (across all active operations)
DTEMP_DELTA_PARAMS = {
    'median': 0.000350901573,
    'scale': 0.100729542332
}

# ==============================================================================
# 5. CONDITION DEVIATION SCORE (CDS) WEIGHTS
# ==============================================================================
WEIGHT_VIBRATION = 0.5
WEIGHT_TEMP_SOLID = 0.3
WEIGHT_DTEMP_DELTA = 0.2

# ==============================================================================
# 6. OPERATIONAL MONITORING THRESHOLDS
# ==============================================================================
THRESHOLD_NORMAL_MAX = 2.5       # CDS_15m < 2.5
THRESHOLD_WATCH_MAX = 4.0        # 2.5 <= CDS_15m < 4.0
THRESHOLD_WARNING_MAX = 6.0      # 4.0 <= CDS_15m < 6.0
# CDS_15m >= 6.0 is High Condition Deviation

STATE_SHUTDOWN = 'Shutdown / Inactive'
STATE_NORMAL = 'Normal'
STATE_WATCH = 'Watch'
STATE_WARNING = 'Warning'
STATE_HIGH = 'High Condition Deviation'

# ==============================================================================
# 7. SENSOR VALIDITY & PHYSICAL BOUNDS
# ==============================================================================
SENSOR_BOUNDS: Dict[str, Dict[str, float]] = {
    'Torque': {'min': 0.0, 'max': 150.0, 'units': '%'},
    'Vibration': {'min': 0.0, 'max': 50.0, 'units': 'mm/s RMS'},
    'Bearing_Temp_SolidEnd': {'min': 0.0, 'max': 150.0, 'units': 'deg C'},
    'Bearing_Temp_LiquidEnd': {'min': 0.0, 'max': 150.0, 'units': 'deg C'}
}
