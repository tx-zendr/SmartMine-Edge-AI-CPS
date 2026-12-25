"""Machine-readable scientific acceptance gate for SmartMine trainers.

Separates successful script execution from scientific target acceptance so missed
thresholds exit nonzero and block checkpoint promotion.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List


def evaluate_energy_metadata(meta_path: Path) -> Dict[str, Any]:
    """Evaluate Energy LightGBM metadata against preserved 5-fold GroupKFold targets."""
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    cv = data["cross_validation"]
    mean_r2 = float(cv["mean_r2"])
    mean_mae = float(cv["mean_mae"])
    checks = [
        {
            "metric": "mean_r2",
            "split": "5-fold GroupKFold(date)",
            "units": "dimensionless",
            "measured": mean_r2,
            "target": ">= 0.65",
            "passed": mean_r2 >= 0.65,
        },
        {
            "metric": "mean_mae",
            "split": "5-fold GroupKFold(date)",
            "units": "L/(km*t)",
            "measured": mean_mae,
            "target": "<= 0.005",
            "passed": mean_mae <= 0.005,
        },
    ]
    passed = all(c["passed"] for c in checks)
    return {
        "model": "energy_sfc_lightgbm",
        "checks": checks,
        "passed": passed,
        "promotion_blocked": not passed,
    }


def evaluate_vibration_metrics(csv_path: Path) -> Dict[str, Any]:
    """Evaluate Vibration CBM GroupKFold metrics against preserved AUC target."""
    rows = {r["Metric"]: float(r["Value"]) for r in csv.DictReader(csv_path.open(encoding="utf-8"))}
    auc = rows["ROC-AUC"]
    brier = rows["Brier Score"]
    checks = [
        {
            "metric": "ROC-AUC",
            "split": "5-fold GroupKFold(Speed-Load)",
            "units": "probability",
            "measured": auc,
            "target": ">= 0.85",
            "passed": auc >= 0.85,
        },
        {
            "metric": "Brier Score",
            "split": "5-fold GroupKFold(Speed-Load)",
            "units": "probability^2",
            "measured": brier,
            "target": "<= 0.15",
            "passed": brier <= 0.15,
        },
    ]
    passed = all(c["passed"] for c in checks)
    return {
        "model": "vibration_cbm",
        "checks": checks,
        "passed": passed,
        "promotion_blocked": not passed,
    }


def evaluate_all_reports(models_dir: Path) -> Dict[str, Any]:
    """Evaluate available training output reports and return overall acceptance verdict."""
    results: List[Dict[str, Any]] = []
    energy_meta = models_dir / "model_configurations" / "energy_model_metadata.json"
    if energy_meta.is_file():
        results.append(evaluate_energy_metadata(energy_meta))
    vib_csv = models_dir / "model_configurations" / "cbm_model_metrics.csv"
    if vib_csv.is_file():
        results.append(evaluate_vibration_metrics(vib_csv))
    if not results:
        raise FileNotFoundError(f"No training acceptance reports found under {models_dir / 'model_configurations'}")
    overall_passed = all(r["passed"] for r in results)
    return {
        "models": results,
        "overall_passed": overall_passed,
        "promotion_blocked": not overall_passed,
    }
