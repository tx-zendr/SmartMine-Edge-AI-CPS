# Deployment Guide (Local Replay & Web Stack)

## 1. Isolated 5-Model Replay (`deployment/research_demo/`)

The isolated demo serves a self-contained loopback server (`127.0.0.1:8765`) verifying a pinned SHA-256 manifest (`PIN = ddf86b64ff6310fc657d6cf5a3d561aaadc48ff0d7ef328eeaae9db9847c4d99`) and exact package versions (`versions.json`) before loading any code or weights.

### Local Provisioning

Option A — Copy a verified bundle from private storage into git-ignored `ml_staging/isolated_demo/`:

```powershell
python scripts/provision_assets.py --private-assets <path-to-Private-Assets>
```

Option B — Point directly to an external verified bundle without copying:

```powershell
$env:SMARTMINE_ISOLATED_DEMO_DIR = "<path-to-Private-Assets>\isolated_demo"
```

Option C — Reassemble from verified private corrective artifacts and raw PHM23 recordings:

```powershell
$env:SMARTMINE_PRIVATE_ASSETS_DIR = "<path-to-Private-Assets>"
$env:SMARTMINE_DATASETS_DIR = "<path-to-data>"
python -I -B deployment/research_demo/prepare.py
```

### Verification & Launch

```powershell
$env:OMP_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"; $env:OPENBLAS_NUM_THREADS="1"
python -I -B deployment/research_demo/verify.py
./deployment/research_demo/start.ps1
```

Expect `48 combinations passed: 20 supported, 28 withheld`, plus startup tamper rejection, out-of-bounds rate (`422`), swapped axes (`422`), outage (`503`), and origin checks (`403`).

## 2. Django Web Application (`apps/backend/`)

Configure `SMARTMINE_MODELS_DIR` and `SMARTMINE_DATASETS_DIR` (or copy into `./models` and `./data`), initialize a local SQLite DB, and run on loopback:

```powershell
cd apps/backend
python manage.py migrate
python manage.py check
cd ..\..
python scripts/run_server.py
```

For non-debug runs, set `DJANGO_DEBUG=False`, a strong `DJANGO_SECRET_KEY`, and `DJANGO_ALLOWED_HOSTS=localhost,127.0.0.1`. Do not expose the loopback prototype directly to untrusted networks without TLS, authentication review, and site acceptance gates.
