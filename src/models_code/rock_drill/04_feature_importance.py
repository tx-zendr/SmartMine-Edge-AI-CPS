"""
04_feature_importance.py
Extracts tree-based feature importances across the 5 GroupKFold models:
1. Gini impurity feature importance from Random Forest.
2. Gain / Weight feature importance from XGBoost.
3. Ranks top 20 predictive features and saves:
   - models/predictive_maintenance/phm_rock_drill/results/feature_importance.csv
   - models/predictive_maintenance/phm_rock_drill/figures/top_20_feature_importance.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

import sys
from pathlib import Path

from src.config import (
        ROCK_DRILL_FEATURES_PARQUET,
        ROCK_DRILL_METRICS_DIR,
        ROCK_DRILL_FIGURES_DIR
    )
PROCESSED_PQ = str(ROCK_DRILL_FEATURES_PARQUET)
OUT_RESULTS = str(ROCK_DRILL_METRICS_DIR)
OUT_FIGS = str(ROCK_DRILL_FIGURES_DIR)

os.makedirs(OUT_RESULTS, exist_ok=True)
os.makedirs(OUT_FIGS, exist_ok=True)

def main():
    print("--- 04: COMPUTING FEATURE IMPORTANCES ---")
    df = pd.read_parquet(PROCESSED_PQ)

    meta_cols = ["cycle_id", "individual", "cycle_idx", "raw_length", "fault_label", "fault_name"]
    feature_cols = [c for c in df.columns if c not in meta_cols]

    X = df[feature_cols].values
    y = df["fault_label"].values
    y_xgb = y - 1

    print(f"Training Random Forest on full training set for global Gini importance...")
    rf = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)
    rf.fit(X, y)
    rf_imp = rf.feature_importances_

    print(f"Training XGBoost on full training set for global gain importance...")
    xgb = XGBClassifier(
        n_estimators=100, max_depth=6, learning_rate=0.1,
        eval_metric="mlogloss", random_state=42, n_jobs=-1, tree_method="hist"
    )
    xgb.fit(X, y_xgb)
    xgb_imp = xgb.feature_importances_

    df_imp = pd.DataFrame({
        "feature": feature_cols,
        "channel": [f.split("_")[0] for f in feature_cols],
        "domain": ["Frequency" if "dom" in f or "spec" in f or "band" in f else "Time" for f in feature_cols],
        "rf_gini_importance": rf_imp,
        "xgb_gain_importance": xgb_imp
    })

    # Combined rank score (average normalized importance)
    df_imp["rf_norm"] = df_imp["rf_gini_importance"] / df_imp["rf_gini_importance"].sum()
    df_imp["xgb_norm"] = df_imp["xgb_gain_importance"] / df_imp["xgb_gain_importance"].sum()
    df_imp["composite_importance"] = (df_imp["rf_norm"] + df_imp["xgb_norm"]) / 2.0

    df_imp = df_imp.sort_values(by="composite_importance", ascending=False).reset_index(drop=True)

    imp_csv = os.path.join(OUT_RESULTS, "feature_importance.csv")
    df_imp.to_csv(imp_csv, index=False)
    print(f"Saved feature importance table to: {imp_csv}")

    # Plot Top 20 Features
    top_20 = df_imp.head(20).sort_values(by="composite_importance", ascending=True)

    plt.figure(figsize=(10, 7.5))
    bars = plt.barh(top_20["feature"], top_20["composite_importance"], color="#1f77b4", edgecolor="black", alpha=0.85)
    plt.xlabel("Composite Normalized Feature Importance (RF + XGBoost)", fontsize=11, fontweight="bold")
    plt.title("PHM 2022 Rock Drill: Top 20 Most Predictive Hydraulic Features", fontsize=12, fontweight="bold")
    plt.grid(axis="x", linestyle="--", alpha=0.6)
    plt.tight_layout()

    fig_path = os.path.join(OUT_FIGS, "top_20_feature_importance.png")
    plt.savefig(fig_path, dpi=200)
    plt.close()
    print(f"Saved top 20 feature importance plot to: {fig_path}")

if __name__ == "__main__":
    main()
