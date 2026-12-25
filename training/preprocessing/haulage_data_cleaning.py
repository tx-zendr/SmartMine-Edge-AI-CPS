"""
Data Pipeline Module for SmartMine Resource Optimization
=========================================================
Handles robust Excel ingestion, whitespace trimming, schema mapping,
truck-model capacity-aware payload validation, and data quality auditing.
"""

import os
import json
import logging
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

# Known manufacturer nominal capacity ranges (metric tonnes)
# Used for model-specific sanity filtering rather than arbitrary hard limits
TRUCK_CAPACITY_LIMITS = {
    "CAT 797F": {"min": 250.0, "nominal": 400.0, "max": 480.0},
    "KOM 930E-4SE": {"min": 200.0, "nominal": 315.0, "max": 360.0},
    "KOM 980E": {"min": 250.0, "nominal": 390.0, "max": 450.0},
    "KOM HD1500T": {"min": 0.0, "nominal": 140.0, "max": 180.0}, # Water/support hauler
}

DEFAULT_PAYLOAD_BOUNDS = {"min": 100.0, "max": 550.0}


class HaulageDataLoader:
    """Loads and standardizes raw Excel datasets."""

    def __init__(self, raw_dir: Optional[Path] = None):
        if raw_dir is None:
            env_dir = os.environ.get("SMARTMINE_RO_RAW_DIR")
            if env_dir:
                self.raw_dir = Path(env_dir)
            else:
                repo_raw = Path(__file__).resolve().parents[2] / "data/raw/ro"
                self.raw_dir = repo_raw if repo_raw.exists() else Path("data/raw/ro")
        else:
            self.raw_dir = Path(raw_dir)

    def load_dataset_before(self, filepath: Optional[Path] = None) -> pd.DataFrame:
        """Loads Dataset Before.xlsx, handling trailing unnamed columns and whitespace."""
        path = filepath or (self.raw_dir / "Dataset Before.xlsx")
        if not path.exists():
            raise FileNotFoundError(f"Dataset Before not found at: {path}")

        # The primary sheet is 'Datos'
        df = pd.read_excel(path, sheet_name="Datos")
        # Strip string columns and clean column names
        df.columns = [str(col).strip() for col in df.columns]

        # Filter out trailing empty columns (e.g., Unnamed: 14 to 25)
        core_cols = [
            "FECHA", "TURNO", "CREW_OPE", "COD_EXCAV_OPE", "EXCAV_OPERADOR",
            "EQUIPO", "MODELO_CAMION", "MATERIAL", "COMP_ORIGEN", "COMP_DESTINO",
            "COD_PALA", "MODELO_PALA", "MODELO_PALA_TIPO", "TONELAJE_PLM"
        ]
        available_cols = [c for c in core_cols if c in df.columns]
        df = df[available_cols].copy()

        # Strip whitespace in string columns
        for c in df.select_dtypes(include=["object", "string"]).columns:
            df[c] = df[c].astype(str).str.strip()

        return df

    def load_dataset_after(self, filepath: Optional[Path] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Loads Dataset After.xlsx, returning (df_cycles, df_equipos)."""
        path = filepath or (self.raw_dir / "Dataset After.xlsx")
        if not path.exists():
            raise FileNotFoundError(f"Dataset After not found at: {path}")

        # The cycles sheet is 'Datos ' with header at row 1 (0-indexed)
        df_cycles = pd.read_excel(path, sheet_name="Datos ", header=1)
        df_cycles.columns = [str(col).strip() for col in df_cycles.columns]

        # Drop unnamed leading index columns if present
        valid_cols = [c for c in df_cycles.columns if not c.startswith("Unnamed")]
        df_cycles = df_cycles[valid_cols].copy()

        for c in df_cycles.select_dtypes(include=["object", "string"]).columns:
            df_cycles[c] = df_cycles[c].astype(str).str.strip()

        # Load availability equipment sheet
        df_equipos = pd.read_excel(path, sheet_name="Equipos", header=1)
        df_equipos.columns = [str(col).strip() for col in df_equipos.columns]
        valid_eq_cols = [c for c in df_equipos.columns if not c.startswith("Unnamed")]
        df_equipos = df_equipos[valid_eq_cols].dropna(how="all").copy()

        return df_cycles, df_equipos


class HaulageDataCleaner:
    """Performs validation, outlier handling, and feature extraction."""

    @staticmethod
    def clean_dataset_before(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Cleans baseline dataset, tracking all exclusions with reasons."""
        initial_count = len(df)
        reasons = {}

        # 1. Check null equipment or shovel
        null_equip = df["EQUIPO"].isnull() | (df["EQUIPO"] == "nan") | (df["EQUIPO"] == "")
        null_shovel = df["COD_PALA"].isnull() | (df["COD_PALA"] == "nan") | (df["COD_PALA"] == "")
        reasons["missing_equipment_id"] = int((null_equip | null_shovel).sum())

        # 2. Check integer-overflow artifacts (> 1000t) and zero/negative payloads
        overflow_mask = df["TONELAJE_PLM"] > 1000.0
        reasons["payload_overflow_artifacts"] = int(overflow_mask.sum())

        zero_payload_mask = df["TONELAJE_PLM"] <= 0.0
        reasons["zero_payload_records"] = int(zero_payload_mask.sum())

        # 3. Model-specific capacity sanity check
        invalid_capacity_mask = pd.Series(False, index=df.index)
        for model, limits in TRUCK_CAPACITY_LIMITS.items():
            m_mask = df["MODELO_CAMION"] == model
            # For water trucks (HD1500T), all payload records are 0.0 (non-production hauler)
            if model == "KOM HD1500T":
                continue
            out_of_bounds = m_mask & ((df["TONELAJE_PLM"] < limits["min"]) | (df["TONELAJE_PLM"] > limits["max"]))
            invalid_capacity_mask = invalid_capacity_mask | out_of_bounds

        reasons["model_specific_outliers"] = int((invalid_capacity_mask & ~overflow_mask & ~zero_payload_mask).sum())

        # Production cycles: exclude HD1500T (service truck with 0 tonnage) and invalid records
        valid_mask = (
            ~null_equip &
            ~null_shovel &
            ~overflow_mask &
            ~zero_payload_mask &
            (df["MODELO_CAMION"] != "KOM HD1500T") &
            (df["TONELAJE_PLM"] >= 100.0) &
            (df["TONELAJE_PLM"] <= 550.0)
        )

        df_clean = df[valid_mask].copy()
        df_clean["FECHA"] = pd.to_datetime(df_clean["FECHA"])

        # Feature engineering: date features
        df_clean["day_of_week"] = df_clean["FECHA"].dt.day_name()
        df_clean["calendar_day"] = df_clean["FECHA"].dt.day

        audit = {
            "initial_records": initial_count,
            "cleaned_records": len(df_clean),
            "excluded_records": initial_count - len(df_clean),
            "exclusion_breakdown": reasons,
            "unique_trucks": int(df_clean["EQUIPO"].nunique()),
            "unique_shovels": int(df_clean["COD_PALA"].nunique()),
            "mean_payload_tonnes": float(df_clean["TONELAJE_PLM"].mean()),
            "median_payload_tonnes": float(df_clean["TONELAJE_PLM"].median()),
            "std_payload_tonnes": float(df_clean["TONELAJE_PLM"].std()),
        }

        return df_clean, audit

    @staticmethod
    def clean_dataset_after(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Cleans post-intervention dataset and computes spatial variables."""
        initial_count = len(df)
        reasons = {}

        # 1. Null equipment check
        null_equip = df["truck"].isnull() | (df["truck"] == "nan") | (df["truck"] == "")
        null_shovel = df["excav"].isnull() | (df["excav"] == "nan") | (df["excav"] == "")
        reasons["missing_equipment_id"] = int((null_equip | null_shovel).sum())

        # 2. Check zero payloads
        zero_payload = df["tonnage"] <= 0.0
        reasons["zero_payload_records"] = int(zero_payload.sum())

        # 3. Model capacity checks
        invalid_capacity = pd.Series(False, index=df.index)
        for model, limits in TRUCK_CAPACITY_LIMITS.items():
            m_mask = df["trktype"] == model
            out_bounds = m_mask & ((df["tonnage"] < limits["min"]) | (df["tonnage"] > limits["max"]))
            invalid_capacity = invalid_capacity | out_bounds

        reasons["out_of_bounds_payload"] = int((invalid_capacity & ~zero_payload).sum())

        valid_mask = (
            ~null_equip &
            ~null_shovel &
            ~zero_payload &
            (df["tonnage"] >= 100.0) &
            (df["tonnage"] <= 550.0)
        )

        df_clean = df[valid_mask].copy()

        # Feature engineering: Spatial elevation climb
        if "loadlocelevation" in df_clean.columns and "dumplocelevation" in df_clean.columns:
            df_clean["elevation_gain_m"] = df_clean["dumplocelevation"] - df_clean["loadlocelevation"]

        audit = {
            "initial_records": initial_count,
            "cleaned_records": len(df_clean),
            "excluded_records": initial_count - len(df_clean),
            "exclusion_breakdown": reasons,
            "unique_trucks": int(df_clean["truck"].nunique()),
            "unique_shovels": int(df_clean["excav"].nunique()),
            "mean_payload_tonnes": float(df_clean["tonnage"].mean()),
            "median_payload_tonnes": float(df_clean["tonnage"].median()),
            "std_payload_tonnes": float(df_clean["tonnage"].std()),
            "mean_elevation_gain_m": float(df_clean["elevation_gain_m"].mean()) if "elevation_gain_m" in df_clean.columns else None,
        }

        return df_clean, audit
