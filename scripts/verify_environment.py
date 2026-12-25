#!/usr/bin/env python3
"""Verify package syntax, drive-path hygiene, runtime imports, pip check, and checksums."""

from __future__ import annotations

import argparse
import ast
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.env_config import load_repo_env, resolve_env_path


def check_python_syntax_and_paths() -> None:
    roots = [
        REPO_ROOT / "src",
        REPO_ROOT / "apps",
        REPO_ROOT / "training",
        REPO_ROOT / "deployment",
        REPO_ROOT / "scripts",
        REPO_ROOT / "tests",
    ]
    drive_pat = re.compile(r"[A-Za-z]:[/\\](?:TexAuto|TexMin|SmartMine|Users)[/\\]")
    parsed = 0
    drive_hits = []
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob("*.py"):
            if "__pycache__" in p.parts or ".ipynb_checkpoints" in p.parts:
                continue
            text = p.read_text(encoding="utf-8-sig")
            ast.parse(text, filename=str(p))
            parsed += 1
            for idx, line in enumerate(text.splitlines(), 1):
                if drive_pat.search(line):
                    drive_hits.append(f"{p.relative_to(REPO_ROOT)}:{idx}")
    if drive_hits:
        raise AssertionError(f"Hardcoded drive paths remain in active code: {drive_hits}")
    print(f"[PASS] AST syntax & zero hardcoded drive paths verified across {parsed} .py files")


def check_model_checksums(mode: str) -> None:
    manifest = REPO_ROOT / "configs" / "model_checksums.sha256"
    if not manifest.is_file():
        if mode == "full":
            raise FileNotFoundError(f"Missing required checksum manifest: {manifest}")
        print("[INFO] No configs/model_checksums.sha256 found; skipping checksum verification")
        return

    models_root = resolve_env_path("SMARTMINE_MODELS_DIR", REPO_ROOT / "models", REPO_ROOT, must_be_dir=True)
    if not models_root.exists():
        if mode == "full":
            raise FileNotFoundError(f"Full mode requires provisioned models at {models_root}")
        print(f"[INFO] Asset-free smoke mode ({models_root} not provisioned); model checksum checks omitted.")
        return

    verified = 0
    missing: list[str] = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        expected, rel_str = line.split("  ", 1)
        p = models_root / rel_str
        if not p.is_file():
            p_flat = models_root / "model_files" / Path(rel_str).name
            p = p_flat if p_flat.is_file() else p
        if not p.is_file():
            missing.append(rel_str)
            continue
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        if actual != expected:
            raise AssertionError(f"Checksum mismatch on {p}: {actual} != {expected}")
        verified += 1

    if mode == "full" and missing:
        raise FileNotFoundError(f"Full mode missing {len(missing)} model/config artifacts: {missing[:5]}")
    print(f"[PASS] Verified SHA-256 checksums for {verified} provisioned model/config artifacts ({len(missing)} absent)")


def check_runtime_imports() -> None:
    required = [
        "django", "fastapi", "uvicorn", "httpx", "lightgbm", "xgboost",
        "sklearn", "pandas", "numpy", "scipy", "joblib", "pyarrow",
        "shap", "simpy", "matplotlib", "openpyxl", "pytest", "yaml",
    ]
    for mod in required:
        __import__(mod)
    print(f"[PASS] Imported all {len(required)} core runtime packages")

    optional = [
        ("openmines", "OpenMines DES simulation tests"),
        ("catboost", "Legacy CatBoost comparator benchmark"),
        ("serial", "Arduino USB serial bench logger"),
    ]
    for mod, purpose in optional:
        try:
            __import__(mod)
            print(f"[PASS] Optional package '{mod}' is available ({purpose})")
        except ImportError:
            print(f"[INFO] Optional package '{mod}' not installed ({purpose})")


def check_pip_consistency() -> None:
    res = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
    out = (res.stdout + res.stderr).strip()
    if res.returncode != 0:
        raise RuntimeError(f"Dependency conflict detected by `pip check`:\n{out}")
    print("[PASS] `python -m pip check` reported zero broken requirements")


def main(argv: list[str] | None = None) -> int:
    load_repo_env(REPO_ROOT)
    parser = argparse.ArgumentParser(description="Verify SmartMine environment and optional/full asset integrity.")
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    args = parser.parse_args(argv)

    check_python_syntax_and_paths()
    check_runtime_imports()
    check_pip_consistency()
    check_model_checksums(args.mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
