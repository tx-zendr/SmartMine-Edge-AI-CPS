#!/usr/bin/env python3
"""Provision and verify local private assets for SmartMine Edge AI-CPS.

Supports staged private bundles (`--private-assets`), external read-only datasets
(`--datasets` / `SMARTMINE_DATASETS_DIR`), optional reports root (`--reports`),
`--dry-run`, `--verify-only`, and mode-scoped validation (`smoke`, `demo`, `training`, `full`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.env_config import load_repo_env, resolve_env_path

ISOLATED_DEMO_MANIFEST_SHA256 = "ddf86b64ff6310fc657d6cf5a3d561aaadc48ff0d7ef328eeaae9db9847c4d99"

# Small essential datasets staged from Private-Assets into repo-relative git-ignored ./data
SMALL_DATASET_MAPPINGS: List[Tuple[str, str, str]] = [
    ("training_data/energy/open_pit_coal_mine_autonomous_fuel_292_shifts.xlsx", "data/raw/energy/open_pit_coal_mine_autonomous_fuel_292_shifts.xlsx", "training"),
    ("processed_energy/fuel_consumption_292_shifts_cleaned.parquet", "data/processed/energy/fuel_consumption_292_shifts_cleaned.parquet", "full"),
    ("training_data/pm/phm_rock_drill_features.parquet", "data/processed/pm/phm_rock_drill/phm_rock_drill_features.parquet", "training"),
    ("training_data/pm/phm_rock_drill_reserved_ref_cycles.parquet", "data/processed/pm/phm_rock_drill/phm_rock_drill_reserved_ref_cycles.parquet", "training"),
    ("training_data/pm/phm_vibration_features.parquet", "data/processed/pm/phm_vibration_2023/phm_vibration_features.parquet", "training"),
    ("processed_ro/haulage_before_cleaned.parquet", "data/processed/ro/haulage_before_cleaned.parquet", "full"),
    ("processed_ro/haulage_after_cleaned.parquet", "data/processed/ro/haulage_after_cleaned.parquet", "full"),
]

# External datasets verified in place under --datasets / SMARTMINE_DATASETS_DIR / ./data (not copied)
EXTERNAL_DATASET_REQUIRED_FULL: List[str] = [
    "processed/pm/phm_rock_drill/phm_rock_drill_val_ind7.parquet",
    "processed/pm/phm_rock_drill/phm_rock_drill_val_ind8.parquet",
    "processed/pm/phm_rock_drill/phm_rock_drill_test_ind3.parquet",
    "processed/pm/phm_vibration_2023/phm_vibration_test_features.parquet",
    "raw/pm/cfg42/CFG_42_EDS_Data_clean.csv",
    "processed/pm/cfg42/cfg42_engineered_features.parquet",
    "raw/ro/Dataset Before.xlsx",
    "raw/ro/Dataset After.xlsx",
    "raw/supporting/equipment_failure.csv",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def safe_dest(base: Path, rel: Path) -> Path:
    """Resolve `base / rel` and reject any path escaping `base`."""
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Unsafe relative path rejected: {rel}")
    resolved = (base / rel).resolve()
    if not resolved.is_relative_to(base.resolve()):
        raise ValueError(f"Path traversal blocked: {resolved} escapes {base}")
    return resolved


def load_trusted_checksums() -> Dict[str, str]:
    """Load trusted SHA-256 digests from configs/model_checksums.sha256."""
    manifest = REPO_ROOT / "configs" / "model_checksums.sha256"
    digests: Dict[str, str] = {}
    if not manifest.is_file():
        return digests
    for line in manifest.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        expected, rel_str = s.split("  ", 1)
        digests[rel_str.replace("\\", "/")] = expected.strip()
    return digests


def cleanup_temp_files(root: Path) -> int:
    """Remove interrupted `.provision_tmp_*` files under `root`."""
    removed = 0
    if not root.exists():
        return 0
    for item in root.rglob(".provision_tmp_*"):
        if item.is_file():
            item.unlink()
            removed += 1
    return removed


def stage_file(
    src: Path,
    dst: Path,
    expected_sha: Optional[str] = None,
    *,
    dry_run: bool = False,
    force: bool = False,
) -> str:
    """Idempotently stage `src` -> `dst` with atomic replace and SHA-256 verification."""
    if not src.is_file():
        raise FileNotFoundError(f"Source asset missing: {src}")
    src_sha = sha256_file(src)
    if expected_sha and src_sha != expected_sha:
        raise RuntimeError(f"Trusted SHA-256 mismatch on source {src}: {src_sha} != {expected_sha}")

    if dst.exists():
        if not dst.is_file():
            raise RuntimeError(f"Destination exists and is not a file: {dst}")
        dst_sha = sha256_file(dst)
        if dst_sha == src_sha:
            return "unchanged"
        if not force:
            raise RuntimeError(
                f"Refusing to overwrite existing different file at {dst} "
                f"(dst={dst_sha[:12]} != src={src_sha[:12]}). Pass --force to replace."
            )

    if dry_run:
        return "would_copy"

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.parent / f".provision_tmp_{os.getpid()}_{dst.name}"
    try:
        shutil.copy2(src, tmp_dst)
        if sha256_file(tmp_dst) != src_sha:
            raise RuntimeError(f"SHA-256 mismatch while staging {src} -> {tmp_dst}")
        os.replace(tmp_dst, dst)
    finally:
        if tmp_dst.exists():
            tmp_dst.unlink()
    return "copied"


def check_model_conflicts(pa: Path) -> List[str]:
    """Detect conflicting same-relative-path files between deployment_models and research_models."""
    conflicts: List[str] = []
    dep_dir = pa / "deployment_models"
    res_dir = pa / "research_models"
    if not (dep_dir.is_dir() and res_dir.is_dir()):
        return conflicts
    dep_files = {p.relative_to(dep_dir).as_posix(): p for p in dep_dir.rglob("*") if p.is_file()}
    for p in res_dir.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(res_dir).as_posix()
        if rel in dep_files and sha256_file(dep_files[rel]) != sha256_file(p):
            conflicts.append(rel)
    return sorted(conflicts)


def verify_isolated_demo_dir(demo_dir: Path) -> List[str]:
    """Verify isolated demo manifest pin and all bundled file hashes."""
    errors: List[str] = []
    manifest_path = demo_dir / "manifest.json"
    if not manifest_path.is_file():
        return [f"Missing isolated_demo/manifest.json in {demo_dir}"]
    manifest_sha = sha256_file(manifest_path)
    if manifest_sha != ISOLATED_DEMO_MANIFEST_SHA256:
        errors.append(
            f"Pinned isolated_demo manifest SHA-256 mismatch: {manifest_sha} != {ISOLATED_DEMO_MANIFEST_SHA256}"
        )
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name, expected in entries.items():
        fp = safe_dest(demo_dir, Path(name))
        if not fp.is_file():
            errors.append(f"Missing isolated_demo artifact: {fp}")
        elif sha256_file(fp) != expected:
            errors.append(f"Corrupt isolated_demo artifact {fp}: {sha256_file(fp)} != {expected}")
    return errors


def write_local_env(datasets_dir: Optional[Path], reports_dir: Optional[Path]) -> Path:
    """Update repo-local `.env` with external read-only asset roots."""
    env_path = REPO_ROOT / ".env"
    lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.is_file() else []
    updates: Dict[str, str] = {}
    if datasets_dir is not None:
        updates["SMARTMINE_DATASETS_DIR"] = str(datasets_dir.resolve())
    if reports_dir is not None:
        updates["SMARTMINE_REPORTS_DIR"] = str(reports_dir.resolve())
    seen = set()
    new_lines = []
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            k = stripped.split("=", 1)[0].strip()
            if k in updates:
                new_lines.append(f"{k}={updates[k]}")
                seen.add(k)
                continue
        new_lines.append(line)
    for k, v in updates.items():
        if k not in seen:
            new_lines.append(f"{k}={v}")
    env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    return env_path


def main(argv: Optional[List[str]] = None) -> int:
    load_repo_env(REPO_ROOT)
    parser = argparse.ArgumentParser(description="Provision and verify local private SmartMine assets.")
    parser.add_argument("--private-assets", type=Path, help="Path to Private-Assets directory")
    parser.add_argument("--datasets", type=Path, help="Path to external read-only datasets root (e.g. R/data)")
    parser.add_argument("--reports", type=Path, help="Optional path to external reports root")
    parser.add_argument("--mode", choices=["smoke", "demo", "training", "full"], default="full")
    parser.add_argument("--dry-run", action="store_true", help="Report planned actions without writing files")
    parser.add_argument("--verify-only", action="store_true", help="Verify provisioned/configured assets without copying")
    parser.add_argument("--write-env", action="store_true", help="Persist --datasets/--reports into repo-local .env")
    parser.add_argument("--force", action="store_true", help="Allow replacing mismatched existing staged files")
    args = parser.parse_args(argv)

    if args.mode == "smoke":
        print("[OK] Smoke mode requires no private assets.")
        return 0

    pa = args.private_assets.resolve() if args.private_assets else None
    datasets_dir = (
        args.datasets.resolve()
        if args.datasets
        else resolve_env_path("SMARTMINE_DATASETS_DIR", REPO_ROOT / "data", REPO_ROOT, must_be_dir=True)
    )
    reports_dir = (
        args.reports.resolve()
        if args.reports
        else resolve_env_path("SMARTMINE_REPORTS_DIR", REPO_ROOT / "reports", REPO_ROOT, must_be_dir=True)
    )

    if not args.verify_only and pa is None:
        parser.error("--private-assets is required unless --verify-only or --mode smoke is used.")

    trusted = load_trusted_checksums()
    missing: List[str] = []
    counts = {"copied": 0, "unchanged": 0, "would_copy": 0}

    if not args.dry_run and not args.verify_only:
        for folder in (REPO_ROOT / "models", REPO_ROOT / "ml_staging", REPO_ROOT / "data", REPO_ROOT / ".local_workspace"):
            cleanup_temp_files(folder)

    # 1. Isolated demo bundle
    if args.mode in ("demo", "full"):
        dst_demo = resolve_env_path("SMARTMINE_ISOLATED_DEMO_DIR", REPO_ROOT / "ml_staging" / "isolated_demo", REPO_ROOT)
        if args.verify_only:
            missing.extend(verify_isolated_demo_dir(dst_demo))
        else:
            src_demo = pa / "isolated_demo"
            errs = verify_isolated_demo_dir(src_demo)
            if errs:
                missing.extend(errs)
            else:
                for item in sorted(src_demo.iterdir()):
                    if item.is_file():
                        dst = safe_dest(dst_demo, Path(item.name))
                        st = stage_file(item, dst, dry_run=args.dry_run, force=args.force)
                        counts[st] += 1

    # 2. Models & configs
    if args.mode in ("full", "training") and not args.verify_only:
        conflicts = check_model_conflicts(pa)
        if conflicts:
            raise RuntimeError(f"Conflicting files between deployment_models and research_models: {conflicts}")
        dst_models = resolve_env_path("SMARTMINE_MODELS_DIR", REPO_ROOT / "models", REPO_ROOT)
        for sub in ("deployment_models", "research_models"):
            src_sub = pa / sub
            if not src_sub.is_dir():
                missing.append(f"Missing directory {src_sub}")
                continue
            for item in sorted(src_sub.rglob("*")):
                if not item.is_file():
                    continue
                rel = item.relative_to(src_sub)
                rel_posix = rel.as_posix()
                dst = safe_dest(dst_models, rel)
                st = stage_file(item, dst, trusted.get(rel_posix), dry_run=args.dry_run, force=args.force)
                counts[st] += 1

    if args.mode in ("full", "training") and args.verify_only:
        dst_models = resolve_env_path("SMARTMINE_MODELS_DIR", REPO_ROOT / "models", REPO_ROOT)
        for rel_posix, expected_sha in trusted.items():
            cand = safe_dest(dst_models, Path(rel_posix))
            if not cand.is_file():
                missing.append(f"Missing model/config artifact: {cand}")
            elif sha256_file(cand) != expected_sha:
                missing.append(f"Checksum mismatch on {cand}")

    # 3. Evaluation metrics (full mode)
    if args.mode == "full" and not args.verify_only:
        src_metrics = pa / "evaluation_metrics"
        if not src_metrics.is_dir():
            missing.append(f"Missing directory {src_metrics}")
        else:
            dst_metrics = REPO_ROOT / ".local_workspace" / "generated_artifacts"
            for item in sorted(src_metrics.rglob("*")):
                if item.is_file():
                    rel = item.relative_to(src_metrics)
                    st = stage_file(item, safe_dest(dst_metrics, rel), dry_run=args.dry_run, force=args.force)
                    counts[st] += 1

    # 4. Small essential datasets staged into repo-relative ./data (or --datasets if writable? Always stage small sets to ./data or datasets_dir)
    if args.mode in ("full", "training"):
        needed_small = [m for m in SMALL_DATASET_MAPPINGS if (args.mode == "full" or m[2] == "training")]
        if args.verify_only:
            for _, rel_dst, _ in needed_small:
                rel_sub = Path(rel_dst).relative_to("data")
                if not ((REPO_ROOT / rel_dst).is_file() or (datasets_dir / rel_sub).is_file()):
                    missing.append(f"Missing small dataset: {rel_dst} (also checked {datasets_dir / rel_sub})")
        else:
            for rel_src, rel_dst, _ in needed_small:
                src = safe_dest(pa, Path(rel_src))
                dst = safe_dest(REPO_ROOT, Path(rel_dst))
                if not src.is_file():
                    missing.append(f"Missing private input {src} -> expected for {rel_dst}")
                else:
                    st = stage_file(src, dst, dry_run=args.dry_run, force=args.force)
                    counts[st] += 1

    # 5. External large datasets verified in place (no multi-GB copying!)
    if args.mode == "full":
        for rel in EXTERNAL_DATASET_REQUIRED_FULL:
            cand_ext = datasets_dir / rel
            cand_repo = REPO_ROOT / "data" / rel
            if not (cand_ext.is_file() or cand_repo.is_file()):
                missing.append(
                    f"Missing external dataset '{rel}' (checked {cand_ext} and {cand_repo}). "
                    f"Pass --datasets <path_to_data_root> or set SMARTMINE_DATASETS_DIR."
                )

    if args.write_env and not args.dry_run and not args.verify_only:
        env_written = write_local_env(args.datasets, args.reports)
        print(f"[OK] Updated {env_written}")

    print(
        f"[SUMMARY] mode={args.mode} dry_run={args.dry_run} verify_only={args.verify_only} "
        f"copied={counts['copied']} unchanged={counts['unchanged']} would_copy={counts['would_copy']}"
    )
    if missing:
        print("[MISSING / FAILED INVENTORY]", file=sys.stderr)
        for item in missing:
            print(f"  - {item}", file=sys.stderr)
        return 1

    print("[OK] All required assets for mode verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
