# Data & Model Contracts

Machine-readable checksums and provenance metadata live in `configs/asset_manifest.json` and `configs/model_checksums.sha256`.

## External Datasets (Excluded from Git)

| ID | Asset | Dimensions / Rate | Expected Local Path | Notes |
|---|---|---|---|---|
| `PHM22-ROCK-DRILL` | Hydraulic Drill 50 kHz CSVs & Parquet | 34,045 dev cycles, 54 features, 50 kHz | `data/processed/pm/phm_rock_drill/phm_rock_drill_features.parquet` | Units 1,2,4,5,6 labeled; Units 7,8 val & Unit 3 test blind. |
| `CFG42-CENTRIFUGE` | ABB 800xA 1-min SCADA Series | 525,600 rows, 39 cols, 1/60 Hz | `data/raw/pm/cfg42/CFG_42_EDS_Data_clean.csv` | Includes 58,704 forward-filled rows from upstream clean CSV. |
| `PHM23-VIBRATION` | 45 kW Motor + Spur Gearbox | 2,016 dev / 800 test bursts, 73/71 features, 20.48 kHz | `data/processed/pm/phm_vibration_2023/phm_vibration_features.parquet` | External test records lack confirmed mixed-class ground truth. |
| `HAULAGE-DISPATCH-RO` | Open-Pit Truck-Shovel Logs | 50,016 Before / 28,864 After cleaned | `data/raw/ro/Dataset Before.xlsx`, `Dataset After.xlsx` | Contains operator PII; **withheld from public distribution**. |
| `ENERGY-COAL-FUEL` | Autonomous Haul Shift Workbook | 292 shifts (160 mileage NaNs, 143 fuel NaNs) | `data/processed/energy/fuel_consumption_292_shifts_cleaned.parquet` | Null-preserving; ML restricted to 5 observed `(truck, rqi, lift)` strata. |

## Serialized Pipeline & Model Import Contracts

Wrapped pipelines (`rock_drill_pipeline.joblib`, `vibration_cbm_pipeline.joblib`, `cfg42_pipeline.joblib`) unpickle classes under `src.pm.core.*`. Keep `src` installed or on `PYTHONPATH` when loading them.

## Compatibility & Reproducibility Notes

- Full isolated replay checks exact `versions.json` package matches (`Python 3.15.0`, `numpy==2.5.4`, `pandas==3.0.6`, `joblib==1.6.0`, `scikit-learn==1.9.1`).
- **Existing-bundle demo provisioning** (`scripts/provision_assets.py --mode demo`) is reproducible from `Private-Assets/isolated_demo/`. **Optional bundle reconstruction** (`deployment/research_demo/prepare.py`) additionally requires upstream research staging files (`ml_staging/corrective/`, `ml_staging/level2/CFG/measured.parquet`, `docs/ml/corrective/`, `scripts/ml_audit/`, and raw `Data_Challenge_PHM2023_test_data`) not included in the minimal `Private-Assets` bundle.
- **Scientific acceptance**: The baseline energy LightGBM trainer achieves 5-fold `GroupKFold(date)` `R² = 0.8161` (`>= 0.65` target) but `MAE = 0.00572 L/(km·t)` (`> 0.005` target), so `scripts/check_training_acceptance.py` exits nonzero and blocks promotion pending improved site mileage/fuel completeness.
- Legacy Fold-1 comparators (`models/rock_drill/*.joblib`) were serialized under `scikit-learn==1.7.1` and emit `InconsistentVersionWarning` under newer `scikit-learn` versions.
- Benchmark Fold-1 linear/SVM/MLP checkpoints (`logistic_regression_f1.joblib`, `rbf-svm_f1.joblib`, `mlp_f1.joblib`) require external standardization matching their training fold.
