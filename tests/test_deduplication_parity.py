"""Behavioral parity and non-duplication tests for consolidated modules."""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.smoke

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_pm_integration_wrapper_shares_authoritative_symbols() -> None:
    backend_dir = str(REPO_ROOT / "apps" / "backend")
    if backend_dir not in sys.path:
        sys.path.insert(0, backend_dir)

    import src.resource_optimization.pm_integration as auth_mod
    import apps.resource_opt.pm_integration as shim_mod

    assert shim_mod.PMROIntegrationManager is auth_mod.PMROIntegrationManager
    assert shim_mod.UnknownEquipmentPolicy is auth_mod.UnknownEquipmentPolicy


def test_training_wrappers_delegate_without_import_execution() -> None:
    wrappers = [
        ("training/feature_engineering/04_feature_importance.py", "src/models_code/rock_drill/04_feature_importance.py"),
        ("training/preprocessing/01_validate_pm_data.py", "src/models_code/rock_drill/feature_extraction/01_validate_pm_data.py"),
        ("training/preprocessing/02_preprocess_pm_data.py", "src/models_code/rock_drill/feature_extraction/02_preprocess_pm_data.py"),
        ("training/feature_engineering/03_extract_rock_drill_features.py", "src/models_code/rock_drill/feature_extraction/03_extract_pm_features.py"),
        ("training/preprocessing/01_prepare_pm_modeling_data.py", "src/models_code/rock_drill/training/01_prepare_pm_modeling_data.py"),
        ("training/feature_engineering/haulage_parameter_estimation.py", "src/resource_optimization/parameter_estimation/estimator.py"),
    ]
    for wrapper_rel, target_rel in wrappers:
        wrapper = REPO_ROOT / wrapper_rel
        target = REPO_ROOT / target_rel
        assert wrapper.is_file() and target.is_file()
        tree = ast.parse(wrapper.read_text(encoding="utf-8"))
        # Must remain a thin wrapper (< 25 AST statements), never a full copy
        assert len(tree.body) <= 15, f"{wrapper_rel} is too large to be a thin wrapper"
        spec = importlib.util.spec_from_file_location("chk_wrap_" + wrapper.stem, wrapper)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert Path(mod.TARGET).resolve() == target.resolve()
