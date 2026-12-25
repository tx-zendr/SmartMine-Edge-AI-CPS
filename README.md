# SmartMine Edge AI-CPS

Research and reference cyber-physical software platform for mining machinery condition monitoring, discrete-event fleet dispatch optimization, and haulage fuel scenario modeling.

> **Scope & Status:** Supervised local software and offline dataset replay prototype. Missing models or datasets fail closed as `UNAVAILABLE`. Physical hardware deployment, field actuation, continuous radio telemetry, and operational cost-saving claims are **out of scope / unvalidated** (see [Hardware & Limitations](docs/HARDWARE_AND_LIMITATIONS.md)).

---

## Repository Structure

```text
SmartMine-Edge-AI-CPS/
├── src/                      # Authoritative shared Python package (`src.pm`, `src.resource_optimization`, `src.models_code`)
├── apps/
│   ├── backend/              # Django backend (`manage.py`, `smartmine/`, `apps/`, `fastapi_edge/`, migrations)
│   └── frontend/             # Django HTML templates and static assets
├── training/                 # Reproducible feature extraction, preprocessing & model training entry points
├── deployment/
│   ├── bench/                # Arduino Nano 33 BLE Sense Rev2 low-rate USB sketch (`bench.ino`)
│   └── research_demo/        # Isolated loopback 5-model replay server & verification matrix
├── configs/                  # YAML config, `asset_manifest.json`, and `model_checksums.sha256`
├── scripts/                  # Setup, launcher, asset provisioning, verification, and benchmark scripts
├── tests/                    # Automated `pytest` suites (asset-free `smoke` and full asset validation)
├── docs/                     # Setup, architecture, data/model contracts, deployment, licenses & limitations
├── .env.example              # Portable environment variable template (copy to `.env`, never commit `.env`)
├── pyproject.toml            # Editable/installable package configuration (`src*`) + pytest config
├── requirements.txt          # Core, web, training, and test dependencies
├── requirements-lock.txt     # Exact Python 3.15.0 runtime lock observed during validation
├── bench-requirements.txt    # Serial bench logger dependency (`pyserial>=3.5,<4`)
└── LICENSE                   # Repository license file (see `docs/THIRD_PARTY_NOTICES.md`)
```

Private datasets, trained model checkpoints, fellowship submissions, audit dumps, workflow scratch files, and backup snapshots are excluded from this repository and tracked in `configs/asset_manifest.json`.

---

## Quickstart (Installation)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

Copy `.env.example` to `.env` if you want repo-local defaults (explicit process environment variables always take precedence over `.env`, and relative paths resolve from the repository root). See [Installation Guide](docs/INSTALLATION_GUIDE.md) for Python package compatibility (`scikit-learn==1.7.1` legacy checkpoints vs modern runtime, optional `catboost`, and isolated `openmines==0.2.0`).

---

## Running Verification Tests

### 1. Asset-Free Smoke Suite (No private data or checkpoints required)

Runs environment & `pip check` verification, deterministic streaming, LP optimization, PM-to-RO integration, fail-closed missing-asset checks, and Django schema/migration checks using a disposable SQLite database:

```powershell
python scripts/verify_environment.py --mode smoke
python -m pytest -m smoke
```

For Django checks and asset-free backend tests (from a clean checkout without private models/datasets):

```powershell
cd apps/backend
python manage.py check
python manage.py makemigrations --check --dry-run
python manage.py test apps.workorders apps.accounts apps.core apps.resource_opt apps.pm.tests.PMServiceAndViewsTestCase.test_missing_datasets_fail_closed_in_streamer_and_fleet_api apps.pm.tests.PMServiceAndViewsTestCase.test_rock_drill_view_missing_model_operator_error apps.energy.tests.EnergyModuleTestCase.test_missing_or_broken_model_is_unavailable --noinput
```

### 2. Full Local Validation (Requires provisioned private assets)

Stage small local checkpoints/inputs into git-ignored directories (`models/`, `data/`, `ml_staging/isolated_demo/`, `.local_workspace/`) and point `--datasets` to your read-only external dataset store (without duplicating multi-gigabyte raw folders):

```powershell
python scripts/provision_assets.py --private-assets <path-to-Private-Assets> --datasets <path-to-external-data> --mode full --write-env
python scripts/verify_environment.py --mode full
python -m pytest -m "not requires_openmines"
cd apps/backend && python manage.py test --noinput
```

To evaluate trainer outputs against scientific acceptance gates (exiting nonzero and blocking promotion if a target such as energy `MAE <= 0.005 L/(km*t)` is missed):

```powershell
python scripts/training_smoke.py --enforce-acceptance
python scripts/check_training_acceptance.py --models-dir <path-to-models-output>
```

### 3. Isolated 5-Model Replay Verification

```powershell
# Ensure ml_staging/isolated_demo/ is provisioned (or SMARTMINE_ISOLATED_DEMO_DIR is set)
python -I -B deployment/research_demo/verify.py
# Interactive launch on http://127.0.0.1:8765/
./deployment/research_demo/start.ps1
```

---

## Launching the Web Applications

```powershell
# Django web platform (http://127.0.0.1:8000)
python scripts/run_server.py

# FastAPI unified portal (optional, run from apps/backend)
cd apps/backend
uvicorn fastapi_edge.unified.app:unified_app --host 127.0.0.1 --port 8010
```

Set `DJANGO_SECRET_KEY` and `DJANGO_DEBUG=False` before any non-local configuration (loopback-only defaults apply).

---

## Documentation Index

- [Installation Guide](docs/INSTALLATION_GUIDE.md)
- [System Architecture](docs/SYSTEM_ARCHITECTURE.md)
- [Data & Model Contracts](docs/DATA_AND_MODEL_CONTRACTS.md)
- [Deployment Guide](docs/DEPLOYMENT_GUIDE.md)
- [Hardware Scope & Limitations](docs/HARDWARE_AND_LIMITATIONS.md)
- [Third-Party Notices & Licensing](docs/THIRD_PARTY_NOTICES.md)
