"""
Centrifuge Condition Monitoring Service.
Wraps the real CFG-42 causal streaming pipeline for web simulation and telemetry.
"""

import os
from pathlib import Path
from datetime import datetime, timedelta
import random
import pandas as pd
from src.pm.cfg42_streaming_pipeline import CFG42StreamingPipeline
from src.pm.cfg42_constants import HUBER_MODELS, SENSOR_BOUNDS

BASE_DIR = Path(__file__).resolve().parent.parent.parent


def _resolve_report_csv(*parts: str):
    env_reports = os.environ.get('SMARTMINE_REPORTS_DIR', '').strip()
    env_datasets = os.environ.get('SMARTMINE_DATASETS_DIR', '').strip()
    repo_root = BASE_DIR.parent.parent
    cands = []
    if env_reports:
        cands.append(Path(env_reports).joinpath(*parts))
    if env_datasets:
        cands.append(Path(env_datasets) / parts[-1])
    cands.extend([
        repo_root / 'reports' / Path(*parts),
        BASE_DIR / 'reports' / Path(*parts),
    ])
    return next((p for p in cands if p.exists()), None)

# Singleton pipeline instance for live web simulation
_STREAMING_PIPELINE = CFG42StreamingPipeline()

def get_centrifuge_pipeline():
    return _STREAMING_PIPELINE

def run_streaming_step(torque: float, vibration: float, temp_solid: float, temp_liquid: float, timestamp=None):
    """
    Executes a single causal observation through the frozen CFG42 pipeline.
    """
    pipeline = get_centrifuge_pipeline()
    if timestamp is None:
        timestamp = datetime.now()

    obs = {
        'timestamp': timestamp,
        'Torque': float(torque),
        'Vibration': float(vibration),
        'Bearing_Temp_SolidEnd': float(temp_solid),
        'Bearing_Temp_LiquidEnd': float(temp_liquid),
        'TempSolid': float(temp_solid),
        'TempLiquid': float(temp_liquid)
    }

    # Process through causal pipeline
    output = pipeline.process_observation(obs)
    output['state'] = output.get('monitoring_state', output.get('state', 'NORMAL')).upper()
    output['composite_score'] = output.get('instantaneous_cds', output.get('composite_score', 0.0))
    output['buffer_count'] = output.get('buffer_length', 1)
    return output

def get_candidate_anomalies(limit: int = 25):
    """Loads historical verified candidate anomalies from EDA report."""
    csv_path = _resolve_report_csv('eda', 'cfg42', 'cfg42_candidate_anomalies.csv')
    if csv_path is not None:
        df = pd.read_csv(csv_path)
        records = df.head(limit).to_dict(orient='records')
        return records
    return []

def get_centrifuge_sensor_stats():
    """Loads physical sensor statistics and bounds."""
    stats_path = _resolve_report_csv('eda', 'cfg42', 'CFG42_SENSOR_STATISTICS.csv')
    if stats_path is not None:
        df = pd.read_csv(stats_path)
        return df.to_dict(orient='records')
    return []
