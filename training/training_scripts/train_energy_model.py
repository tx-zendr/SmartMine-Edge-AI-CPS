"""
Train Energy Optimization Model (LightGBM Specific Fuel Consumption Regressor)
==============================================================================
Loads the 292 shift records from open_pit_coal_mine_autonomous_fuel_292_shifts.xlsx,
cleans and structures the feature space, saves processed Parquet/CSV artifacts,
performs 5-Fold Cross-Validation, fits on all 292 records, and saves the trained model.
"""

import os
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

BASE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BASE_DIR.parent


def _resolve_energy_raw() -> Path:
    env_dir = os.environ.get('SMARTMINE_DATASETS_DIR', '').strip()
    cands = []
    if env_dir:
        ed = Path(env_dir)
        cands.extend([
            ed / 'energy' / 'open_pit_coal_mine_autonomous_fuel_292_shifts.xlsx',
            ed / 'raw' / 'energy' / 'open_pit_coal_mine_autonomous_fuel_292_shifts.xlsx',
            ed / 'raw' / 'energy' / 'pone.0236128.s001.xlsx',
            ed / 'open_pit_coal_mine_autonomous_fuel_292_shifts.xlsx',
        ])
    cands.extend([
        BASE_DIR / 'data' / 'energy' / 'open_pit_coal_mine_autonomous_fuel_292_shifts.xlsx',
        REPO_ROOT / 'data' / 'raw' / 'energy' / 'open_pit_coal_mine_autonomous_fuel_292_shifts.xlsx',
        REPO_ROOT / 'data' / 'raw' / 'energy' / 'pone.0236128.s001.xlsx',
    ])
    return next((p for p in cands if p.exists()), cands[0])


def _resolve_energy_processed_dir() -> Path:
    env_out = os.environ.get('SMARTMINE_PROCESSED_OUT_DIR', '').strip()
    if env_out:
        return Path(env_out) / 'energy'
    env_dir = os.environ.get('SMARTMINE_DATASETS_DIR', '').strip()
    if (BASE_DIR / 'data' / 'energy').exists():
        return BASE_DIR / 'data' / 'energy'
    if env_dir:
        return Path(env_dir) / 'processed' / 'energy'
    return REPO_ROOT / 'data' / 'processed' / 'energy'


def _resolve_output_roots():
    env_models = os.environ.get('SMARTMINE_MODELS_DIR', '').strip()
    if env_models:
        root = Path(env_models)
        return root / 'model_files', root / 'model_configurations'
    local_deploy_out = BASE_DIR.parent / '02_Trained_Models'
    if local_deploy_out.exists():
        return local_deploy_out / 'model_files', local_deploy_out / 'model_configurations'
    return REPO_ROOT / 'models' / 'model_files', REPO_ROOT / 'models' / 'model_configurations'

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


def load_and_clean_fuel_dataset(export=True):
    raw_path = _resolve_energy_raw()
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw fuel dataset not found at {raw_path}")

    df_raw = pd.read_excel(str(raw_path), header=0)
    # Row 0 has Chinese headers; Rows 1..292 have actual shift data
    df = df_raw.iloc[1:].copy().reset_index(drop=True)

    clean_df = pd.DataFrame()
    clean_df['shift_id'] = np.arange(1, len(df) + 1)
    clean_df['date'] = df['date'].astype(str)
    clean_df['vehicle_model'] = df['vehicle model'].astype(str).str.strip()
    clean_df['sfc_liters_per_km_ton'] = pd.to_numeric(df['Ton-kilometer fuel consumption L / km / t'], errors='coerce')
    clean_df['road_quality'] = pd.to_numeric(df['road quality'], errors='coerce').fillna(1).astype(int)
    clean_df['elevation_lift_m'] = pd.to_numeric(df['Raise height difference'], errors='coerce').fillna(110.0)
    clean_df['shift_work'] = df['shift work'].astype(str).str.strip()
    clean_df['is_night_shift'] = (clean_df['shift_work'].str.lower().str.contains('night')).astype(int)
    clean_df['temp_avg_f'] = pd.to_numeric(df['Average temperature ( ° F )'], errors='coerce').fillna(65.0)
    clean_df['temp_max_f'] = pd.to_numeric(df['Maximum temperature ( ° F )'], errors='coerce').fillna(75.0)
    clean_df['temp_min_f'] = pd.to_numeric(df['Minimum temperature ( ° F )'], errors='coerce').fillna(55.0)
    clean_df['wind_speed_knots'] = pd.to_numeric(df['Average wind speed ( knots )'], errors='coerce').fillna(8.0)
    clean_df['precipitation_in'] = pd.to_numeric(df['Precipitation ( in )'], errors='coerce').fillna(0.0)

    # Missing observations must never enter measured totals.
    clean_df['mileage_km'] = pd.to_numeric(df['Mileage km'], errors='coerce')
    clean_df['actual_fuel_liters'] = pd.to_numeric(df['Actual fueling quantity L'], errors='coerce')
    if not export:
        return clean_df

    # Export processed Parquet and CSV
    processed_dir = _resolve_energy_processed_dir()
    processed_dir.mkdir(parents=True, exist_ok=True)

    parquet_out = processed_dir / 'fuel_consumption_292_shifts_cleaned.parquet'
    csv_out = processed_dir / 'fuel_consumption_292_shifts_cleaned.csv'
    clean_df.to_parquet(parquet_out, index=False)
    clean_df.to_csv(csv_out, index=False)
    print(f"Saved processed dataset ({len(clean_df)} records) to:\n - {parquet_out}\n - {csv_out}")

    return clean_df


def prepare_features(clean_df: pd.DataFrame):
    X = pd.DataFrame(index=clean_df.index)
    X['vm_MT96L'] = (clean_df['vehicle_model'] == 'MT96L').astype(float)
    X['vm_RTH136'] = (clean_df['vehicle_model'] == 'RTH136').astype(float)
    X['vm_SKT105E'] = (clean_df['vehicle_model'] == 'SKT105E').astype(float)
    X['road_quality'] = clean_df['road_quality'].astype(float)
    X['elevation_lift_m'] = clean_df['elevation_lift_m'].astype(float)
    X['is_night_shift'] = clean_df['is_night_shift'].astype(float)
    X['temp_avg_f'] = clean_df['temp_avg_f'].astype(float)
    X['temp_max_f'] = clean_df['temp_max_f'].astype(float)
    X['temp_min_f'] = clean_df['temp_min_f'].astype(float)
    X['wind_speed_knots'] = clean_df['wind_speed_knots'].astype(float)
    X['precipitation_in'] = clean_df['precipitation_in'].astype(float)

    X = X[CANONICAL_ENERGY_FEATURES]
    y = clean_df['sfc_liters_per_km_ton'].values
    return X, y


def train_and_evaluate():
    clean_df = load_and_clean_fuel_dataset()
    X, y = prepare_features(clean_df)

    # 5-Fold Cross Validation
    kf = GroupKFold(n_splits=5)
    r2_scores, mae_scores, rmse_scores = [], [], []

    for fold, (train_idx, val_idx) in enumerate(kf.split(X, groups=clean_df["date"]), 1):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        model = lgb.LGBMRegressor(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.05,
            random_state=42,
            n_jobs=2, verbose=-1
        )
        model.fit(X_tr, y_tr)
        preds = model.predict(X_val)

        r2 = r2_score(y_val, preds)
        mae = mean_absolute_error(y_val, preds)
        rmse = np.sqrt(mean_squared_error(y_val, preds))
        r2_scores.append(r2)
        mae_scores.append(mae)
        rmse_scores.append(rmse)
        print(f"Fold {fold}: R2 = {r2:.4f}, MAE = {mae:.5f} L/(km·t), RMSE = {rmse:.5f}")

    mean_r2 = float(np.mean(r2_scores))
    mean_mae = float(np.mean(mae_scores))
    mean_rmse = float(np.mean(rmse_scores))

    print("\n" + "="*50)
    print(f"Overall 5-Fold Cross-Validation Performance:")
    print(f"R² Score:  {mean_r2:.4f} ± {np.std(r2_scores):.4f} (Threshold >= 0.65)")
    print(f"MAE:       {mean_mae:.5f} ± {np.std(mae_scores):.5f} L/(km·t) (Threshold <= 0.005)")
    print(f"RMSE:      {mean_rmse:.5f} ± {np.std(rmse_scores):.5f} L/(km·t)")
    print("="*50 + "\n")

    # Fit final production model on all 292 records
    prod_model = lgb.LGBMRegressor(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.05,
        random_state=42,
        n_jobs=2, verbose=-1
    )
    prod_model.fit(X, y)

    # Save model artifact
    models_dir, configs_dir = _resolve_output_roots()
    models_dir.mkdir(parents=True, exist_ok=True)
    configs_dir.mkdir(parents=True, exist_ok=True)

    joblib_path = models_dir / 'fuel_sfc_lightgbm.joblib'
    joblib.dump(prod_model, joblib_path, compress=3)
    print(f"Saved trained production model to: {joblib_path}")

    # Feature importance
    importances = dict(zip(CANONICAL_ENERGY_FEATURES, prod_model.feature_importances_.tolist()))

    metadata = {
        'model_type': 'LightGBM Regressor (Specific Fuel Consumption)',
        'target_variable': 'Ton-kilometer fuel consumption L / km / t',
        'training_samples': int(len(clean_df)),
        'feature_count': len(CANONICAL_ENERGY_FEATURES),
        'canonical_features': CANONICAL_ENERGY_FEATURES,
        'feature_importances': importances,
        'cross_validation': {
            'folds': 5, 'group_by': 'date',
            'mean_r2': round(mean_r2, 4),
            'std_r2': round(float(np.std(r2_scores)), 4),
            'mean_mae': round(mean_mae, 5),
            'std_mae': round(float(np.std(mae_scores)), 5),
            'mean_rmse': round(mean_rmse, 5),
            'std_rmse': round(float(np.std(rmse_scores)), 5)
        },
        'hyperparameters': {
            'n_estimators': 100,
            'max_depth': 4,
            'learning_rate': 0.05,
            'random_state': 42
        },
        'scientific_acceptance': {
            'split': '5-fold GroupKFold(date)',
            'units': 'L/(km*t)',
            'targets': {'mean_r2_min': 0.65, 'mean_mae_max': 0.005},
            'passed': bool(mean_r2 >= 0.65 and mean_mae <= 0.005),
            'promotion_blocked': not bool(mean_r2 >= 0.65 and mean_mae <= 0.005),
        },
    }

    meta_path = configs_dir / 'energy_model_metadata.json'
    with open(meta_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved model metadata to: {meta_path}")


if __name__ == '__main__':
    train_and_evaluate()
