"""Run all three trainers on staged inputs into a disposable temp directory. Never writes to packaged models or input datasets."""
import argparse
import ast
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.env_config import load_repo_env, resolve_env_path
from src.training_acceptance import evaluate_all_reports


def main(argv: list[str] | None = None) -> int:
    load_repo_env(REPO_ROOT)
    parser = argparse.ArgumentParser(description="Run staged training smoke test into a disposable temp directory.")
    parser.add_argument("datasets", nargs="?", help="Path to datasets root (defaults to SMARTMINE_DATASETS_DIR or ./data)")
    parser.add_argument(
        "--enforce-acceptance",
        action="store_true",
        help="Exit nonzero if any scientific acceptance threshold is missed (blocks promotion).",
    )
    args = parser.parse_args(argv)

    training_src = REPO_ROOT / "training"
    staged_vib = REPO_ROOT / "data" / "processed" / "pm" / "phm_vibration_2023" / "phm_vibration_features.parquet"
    if args.datasets:
        data_src = Path(args.datasets).resolve()
    elif staged_vib.is_file():
        data_src = (REPO_ROOT / "data").resolve()
    else:
        data_src = resolve_env_path("SMARTMINE_DATASETS_DIR", REPO_ROOT / "data", REPO_ROOT, must_be_dir=True)

    with tempfile.TemporaryDirectory() as directory:
        tmp_root = Path(directory)
        dest_train = tmp_root / "training"
        shutil.copytree(training_src / "training_scripts", dest_train / "training_scripts")
        out_models = tmp_root / "models"
        out_processed = tmp_root / "processed"
        for folder in ("model_files", "model_configurations"):
            (out_models / folder).mkdir(parents=True)
        out_processed.mkdir(parents=True)

        env = dict(os.environ)
        env["SMARTMINE_DATASETS_DIR"] = str(data_src)
        env["SMARTMINE_MODELS_DIR"] = str(out_models)
        env["SMARTMINE_PROCESSED_OUT_DIR"] = str(out_processed)
        env["PYTHONPATH"] = str(REPO_ROOT)

        for name in ("energy_model", "vibration_cbm_model", "rock_drill_lightgbm"):
            subprocess.run(
                [sys.executable, str(dest_train / "training_scripts" / f"train_{name}.py")],
                check=True,
                cwd=dest_train,
                env=env,
            )

        service = REPO_ROOT / "apps" / "backend" / "apps" / "pm" / "vibration_service.py"
        names = next(
            ast.literal_eval(n.value)
            for n in ast.parse(service.read_text(encoding="utf8")).body
            if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "VIBRATION_FEATURE_NAMES_73"
        )
        vib_pq = next(data_src.rglob("phm_vibration_features.parquet"))
        assert names[2:] == pd.read_parquet(vib_pq).columns[10:].tolist()
        e_pq = next(out_processed.rglob("fuel_consumption_292_shifts_cleaned.parquet"))
        e = pd.read_parquet(e_pq)
        assert e.mileage_km.isna().sum() == 160 and e.actual_fuel_liters.isna().sum() == 143
        print("Staged training, missing values and motor feature order verified")

        verdict = evaluate_all_reports(out_models)
        print(
            f"[SCIENTIFIC ACCEPTANCE] overall_passed={verdict['overall_passed']} "
            f"promotion_blocked={verdict['promotion_blocked']}"
        )
        if args.enforce_acceptance and not verdict["overall_passed"]:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
