"""Unit tests for separating training execution from scientific target acceptance."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.training_acceptance import evaluate_all_reports

pytestmark = pytest.mark.smoke

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_energy_meta(models_dir: Path, mean_r2: float, mean_mae: float) -> None:
    cfg = models_dir / "model_configurations"
    cfg.mkdir(parents=True, exist_ok=True)
    (cfg / "energy_model_metadata.json").write_text(
        json.dumps(
            {
                "cross_validation": {
                    "folds": 5,
                    "group_by": "date",
                    "mean_r2": mean_r2,
                    "mean_mae": mean_mae,
                }
            }
        ),
        encoding="utf-8",
    )


def test_acceptance_gate_passes_when_all_targets_met(tmp_path: Path) -> None:
    _write_energy_meta(tmp_path, mean_r2=0.8161, mean_mae=0.0049)
    verdict = evaluate_all_reports(tmp_path)
    assert verdict["overall_passed"] is True
    assert verdict["promotion_blocked"] is False

    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "check_training_acceptance.py"), "--models-dir", str(tmp_path)],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr


def test_acceptance_gate_fails_nonzero_and_blocks_promotion_on_missed_mae(tmp_path: Path) -> None:
    _write_energy_meta(tmp_path, mean_r2=0.8161, mean_mae=0.00572)
    verdict = evaluate_all_reports(tmp_path)
    assert verdict["overall_passed"] is False
    assert verdict["promotion_blocked"] is True

    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "check_training_acceptance.py"), "--models-dir", str(tmp_path)],
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0
    payload = json.loads(res.stdout)
    assert payload["promotion_blocked"] is True
