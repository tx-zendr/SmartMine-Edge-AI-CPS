# Installation Guide

## Requirements

- Python `3.11+` (full local checksummed validation and isolated replay bundle verified on `Python 3.15.0` x86_64 with `requirements-lock.txt`).
- No private binaries or datasets are shipped in Git; asset-free smoke checks work immediately after installing Python dependencies.

## Standard Environment Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e . --no-deps
```

Installing `smartmine-edge-ai-cps` editable (`pip install -e . --no-deps`) ensures `src.*` (including `src.pm.core.*` classes referenced by serialized `.joblib` pipelines) resolves consistently from any working directory (`apps/backend`, `training`, `tests`, or scripts).

## Optional / Isolated Dependencies

1. **Bench Serial Logger:** `pip install -r bench-requirements.txt` (`pyserial>=3.5,<4`).
2. **Legacy `catboost_f1.joblib` Comparator:** Original rock-drill benchmark comparators were serialized with `scikit-learn==1.7.1` and `catboost==1.2.10`. On Python `3.15.0` without a CatBoost wheel, `tests/test_rock_drill_pipeline.py` skips only the unavailable CatBoost binary load; run CatBoost comparators in a dedicated `scikit-learn==1.7.1` + `catboost==1.2.10` environment.
3. **OpenMines (`openmines==0.2.0`):** Upstream OpenMines declares legacy `==` pins (`numpy==1.25.0`, `pandas==2.0.3`, `scipy==1.10.1`) and optional RL packages (`wandb`, `tyro`, `gymnasium`, `openai`, `tensorboard`, `docutils`) unused by discrete-event haulage tests. Install OpenMines in an isolated simulator virtual environment or with `--no-deps` when testing `tests/test_openmines_resource_optimization.py`.

## Environment Configuration

Copy `.env.example` to `.env` (git-ignored) and set paths if your private models, datasets, or isolated replay bundle live outside `./models`, `./data`, and `./ml_staging/isolated_demo`:

- `SMARTMINE_MODELS_DIR`
- `SMARTMINE_DATASETS_DIR`
- `SMARTMINE_REPORTS_DIR`
- `SMARTMINE_ISOLATED_DEMO_DIR`
- `DJANGO_SECRET_KEY` (required when `DJANGO_DEBUG=False`)
