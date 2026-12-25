"""
SmartMine Edge AI-CPS: Unified All-in-One Testing Portal
=========================================================
Consolidates all subsystems into a single master application:
- Subsystem 1: Predictive Maintenance (PM)
  - Epiroc Rock Drill Diagnostics
  - 45 kW Induction Motor & Helical Reducer Vibration CBM
  - Sulzer CFG-42 Industrial Dewatering Centrifuge
- Subsystem 2: Resource Optimization (RO)
  - Empirical Telemetry Cleaning & Bounds Validation
  - SciPy HiGHS LP Fleet Capacity Flow Balancer
  - OpenMines 0.2.0 Discrete-Event Simulation Runner
  - Multi-Replication Monte Carlo Uncertainty Engine
"""

import sys
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import HTMLResponse

REPO_ROOT = Path(__file__).resolve().parents[4]
BACKEND_DIR = REPO_ROOT / "apps" / "backend"
for p in (str(REPO_ROOT), str(BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from fastapi_edge.pmweb.app import app as pm_app
from fastapi_edge.rsrunweb.app import app as ro_app

unified_app = FastAPI(
    title="SmartMine Edge AI-CPS - Unified Test Console",
    description="Unified platform integrating all Predictive Maintenance and Resource Optimization modules.",
    version="1.0.0"
)

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


@unified_app.get("/", response_class=HTMLResponse)
async def serve_unified_portal():
    index_path = TEMPLATES_DIR / "index.html"
    return HTMLResponse(content=index_path.read_text(encoding="utf-8"))


# Mount the individual subsystem apps
unified_app.mount("/pm", pm_app)
unified_app.mount("/ro", ro_app)

# Expose API routes (and ONLY api routes) at root level for seamless iframe / proxy compatibility
for route in pm_app.routes:
    if getattr(route, "path", "").startswith("/api"):
        unified_app.routes.append(route)

for route in ro_app.routes:
    if getattr(route, "path", "").startswith("/api"):
        unified_app.routes.append(route)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:unified_app", host="127.0.0.1", port=8000, reload=True)
