"""Build a separate local replay bundle from verified private artifacts and raw recordings."""
import csv, hashlib, json, io, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

base = Path(__file__).resolve().parent
root = base.parents[1]
dest = Path(os.environ.get("SMARTMINE_ISOLATED_DEMO_DIR", "").strip() or (root / "ml_staging" / "isolated_demo"))
if dest.exists():
    raise SystemExit("Bundle exists. Use start.ps1 to launch it.")

assets_root = Path(os.environ.get("SMARTMINE_PRIVATE_ASSETS_DIR", "").strip() or root)
data_root = Path(os.environ.get("SMARTMINE_DATASETS_DIR", "").strip() or (root / "data"))


def locate(*candidates: Path) -> Path:
    for cand in candidates:
        if cand.exists():
            return cand
    raise FileNotFoundError("Missing required private input; checked: " + ", ".join(str(c) for c in candidates))


artifacts_csv = locate(
    root / "docs/ml/corrective/artifacts.csv",
    assets_root / "docs/ml/corrective/artifacts.csv",
    assets_root / "prepare_inputs/artifacts.csv",
)
hashes = {Path(row["file"]): row["sha256"] for row in csv.DictReader(artifacts_csv.open())}
hashes[Path("scripts/ml_audit/edge_guard.py")] = "63c552dc53d81c9ec876fdd13219c24e60db0873e056f098c24f5df81d0efcec"


def digest(b):
    return hashlib.sha256(b).hexdigest()


def read(rel: str, *alt_paths: Path) -> bytes:
    target = locate(root / rel, assets_root / rel, *alt_paths)
    data = target.read_bytes()
    if digest(data) != hashes[Path(rel)]:
        raise ValueError(f"Checksum mismatch for {rel} ({target})")
    return data


files = {}
for name in ["candidate_api.py", "edge_guard.py", "motor_bands.py"]:
    files[name] = read("scripts/ml_audit/" + name, assets_root / "R_scripts_ml_audit" / name)
for name, path in {
    "motor": "normalized/full",
    "fuel": "blend/full",
    "vibration": "refine/Vibration",
    "solid": "refine/Bearing_Temp_SolidEnd",
    "liquid": "refine/Bearing_Temp_LiquidEnd",
}.items():
    files[name + ".joblib"] = read("ml_staging/corrective/" + path + ".joblib")

blind = locate(
    root / "ml_staging/edge_validation/blind.csv",
    assets_root / "ml_staging_edge_validation/blind.csv",
    assets_root / "ml_staging/edge_validation/blind.csv",
).read_bytes()
assert digest(blind) == "2c5c55434f857bcd7b431e0eec910eda52ade2c77fef6245970b6e292e845ed3"

ref = pd.read_csv(io.BytesIO(blind)).set_index("id")
phm23_dir = locate(
    data_root / "raw/pm/phm_2023/Data_Challenge_PHM2023_test_data",
    root / "data/raw/pm/phm_2023/Data_Challenge_PHM2023_test_data",
)
for ident in [1, 16]:
    r = ref.loc[ident]
    with (phm23_dir / r.file).open("rb") as f:
        x = np.fromstring(f.read(3000000), sep=" ", count=131072).reshape(-1, 4)[:, :3].copy()
    assert digest(x.tobytes()) == r.xyz_sha
    buf = io.BytesIO()
    np.save(buf, x, allow_pickle=False)
    files[str(ident) + ".npy"] = buf.getvalue()

raw = pd.read_parquet(io.BytesIO(read("ml_staging/level2/CFG/measured.parquet")))
ok = raw.notna().all(axis=1) & (raw.Torque > 35) & (raw.Bearing_Temp_LiquidEnd > 0) & raw.Date.diff().eq(pd.Timedelta(minutes=1))
last = int(raw.index[ok.rolling(60).sum() == 60][-1])
rows = raw.iloc[last - 59 : last + 1]
files["cfg.json"] = json.dumps([[r.Date.isoformat(), *r[1:]] for r in rows.itertuples(index=False)], allow_nan=False).encode()
files["versions.json"] = locate(
    root / "docs/ml/corrective/environment.json",
    assets_root / "docs/ml/corrective/environment.json",
).read_bytes()

dest.mkdir(parents=True, exist_ok=True)
for name, data in files.items():
    (dest / name).write_bytes(data)
(dest / "manifest.json").write_text(json.dumps({k: digest(v) for k, v in files.items()}, indent=2))
print(dest, len(files), "verified bundle inputs", rows.Date.iloc[0], rows.Date.iloc[-1])
