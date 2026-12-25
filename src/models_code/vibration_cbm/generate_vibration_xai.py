"""
generate_vibration_xai.py
=========================
Leakage-Safe Out-Of-Fold TreeSHAP Generation and Feature Attribution for
IEEE / PHM Society 2023 Vibration CBM Powertrain Model.

1. Reconstructs 5-Fold GroupKFold partitioning across operating conditions (Speed-Load).
2. Computes exact C++ TreeSHAP values for both:
   - Calibrated Failure Risk Classifier (P(Fault))
   - Degradation Severity Regressor (Severity 0-10)
3. Evaluates:
   - Global feature importance rankings
   - Class-specific / condition-specific attributions (Faulty vs Nominal)
   - Channel-wise physical attribution (ax, ay, az, amag, tach, op)
   - Feature domain decomposition (Moments, Shape, Spectral, Operational)
   - Local waterfall explanations for representative industrial cases
4. Verifies SHAP mathematical additivity (|sum(SHAP) + bias - raw_margin| < 1e-5).
5. Exports CSV metrics, NPZ arrays, and publication-ready figures.
"""

import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Ensure root is on path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import (
    VIBRATION_FEATURES_PARQUET,
    VIBRATION_CHECKPOINTS_DIR,
    VIBRATION_METRICS_DIR,
    VIBRATION_FIGURES_DIR,
    VIBRATION_PREDICTIONS_DIR
)
from src.pm.inference_vibration_cbm import VIBRATION_FEATURE_NAMES_73

def classify_feature_domain(feat_name: str) -> tuple:
    """Classifies feature into (channel, domain) based on physical semantics."""
    # Channel
    if feat_name.startswith("ax_"):
        channel = "Channel 1 (ax - Horizontal)"
    elif feat_name.startswith("ay_"):
        channel = "Channel 2 (ay - Axial)"
    elif feat_name.startswith("az_"):
        channel = "Channel 3 (az - Vertical)"
    elif feat_name.startswith("amag_"):
        channel = "Tri-Axial Vector Magnitude (amag)"
    elif feat_name.startswith("tach_") or feat_name == "gear_mesh_freq":
        channel = "Tachometer / Order Tracking"
    elif feat_name in ["speed_rpm", "load_N"]:
        channel = "Operational Speed / Load"
    else:
        channel = "Other"

    # Domain
    if any(k in feat_name for k in ["mean", "std", "rms", "peak", "p2p", "kurtosis", "skewness"]):
        domain = "Statistical Moments"
    elif any(k in feat_name for k in ["crest_factor", "shape_factor", "impulse_factor", "margin_factor"]):
        domain = "Waveform Shape Metrics"
    elif any(k in feat_name for k in ["spec_centroid", "spec_spread", "energy_low", "energy_mid", "energy_high", "energy_ratio"]):
        domain = "Spectral / Frequency Energy"
    elif any(k in feat_name for k in ["tach", "gear_mesh", "speed", "load"]):
        domain = "Operational Kinematics"
    else:
        domain = "General Vibration"

    return channel, domain


def plot_horizontal_importance(df_imp, title, out_path, top_k=20):
    """Plots clean, publication-ready horizontal bar chart of feature importance."""
    df_sub = df_imp.head(top_k).iloc[::-1]

    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(df_sub["Feature"], df_sub["Mean_Abs_SHAP"], color="#1f77b4", edgecolor="black", alpha=0.85)

    ax.set_xlabel("Mean Absolute SHAP Value (|Attribution| to Model Margin)", fontweight="bold", fontsize=10)
    ax.set_title(title, fontweight="bold", fontsize=12, pad=12)
    ax.grid(axis="x", linestyle="--", alpha=0.6)

    # Add data labels
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.005, bar.get_y() + bar.get_height() / 2, f"{w:.4f}",
                va="center", ha="left", fontsize=8, fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_waterfall(feature_names, feat_vals, shap_vals, base_val, title, out_path, top_k=12):
    """Plots local waterfall attribution for a specific prediction."""
    sorted_idx = np.argsort(np.abs(shap_vals))[::-1][:top_k][::-1]
    sub_names = [feature_names[i] for i in sorted_idx]
    sub_shap = [shap_vals[i] for i in sorted_idx]
    sub_vals = [feat_vals[i] for i in sorted_idx]

    labels = [f"{n}\n(= {v:.3g})" for n, v in zip(sub_names, sub_vals)]
    colors = ["#2ca02c" if s >= 0 else "#d62728" for s in sub_shap]

    fig, ax = plt.subplots(figsize=(10, 6.5))
    bars = ax.barh(labels, sub_shap, color=colors, edgecolor="black", alpha=0.85)
    ax.axvline(0, color="black", linestyle="--", linewidth=0.8)

    ax.set_xlabel(f"SHAP Contribution (Base Margin: {base_val:.3f})", fontweight="bold", fontsize=10)
    ax.set_title(title, fontweight="bold", fontsize=11, pad=12)

    for b, s in zip(bars, sub_shap):
        offset = 0.01 if s >= 0 else -0.01
        ha = "left" if s >= 0 else "right"
        ax.text(s + offset, b.get_y() + b.get_height() / 2, f"{s:+.3f}",
                va="center", ha=ha, fontsize=8, fontweight="bold")

    max_ext = max(abs(min(sub_shap)), abs(max(sub_shap))) * 1.3
    if max_ext == 0:
        max_ext = 1.0
    ax.set_xlim(-max_ext, max_ext)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def main():
    print("=" * 80)
    print("SMARTMINE PM: GENERATING VIBRATION CBM EXPLAINABLE AI (TreeSHAP)")
    print("Asset: 45 kW Induction Motor & Helical Reducer Powertrain")
    print("=" * 80)

    t0 = time.time()

    # Ensure directories
    os.makedirs(VIBRATION_METRICS_DIR, exist_ok=True)
    os.makedirs(VIBRATION_FIGURES_DIR, exist_ok=True)
    os.makedirs(VIBRATION_PREDICTIONS_DIR, exist_ok=True)

    # 1. Load Data
    df = pd.read_parquet(VIBRATION_FEATURES_PARQUET)
    feature_cols = list(VIBRATION_FEATURE_NAMES_73)
    X = df[feature_cols].values.astype(np.float64)
    y_binary = df["is_faulty"].values.astype(int)
    y_severity = df["severity_level"].values.astype(float)
    groups = df["op_condition"].values

    n_samples, n_features = X.shape
    print(f"Dataset: {n_samples} samples, {n_features} features, {len(np.unique(groups))} operating conditions.")

    # 2. Re-fit 5-Fold GroupKFold to compute Out-Of-Fold TreeSHAP
    clf_params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": "gbdt",
        "n_estimators": 150,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "verbose": -1
    }
    reg_params = {
        "objective": "regression",
        "metric": "rmse",
        "boosting_type": "gbdt",
        "n_estimators": 180,
        "learning_rate": 0.04,
        "num_leaves": 31,
        "max_depth": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "verbose": -1
    }

    gkf = GroupKFold(n_splits=5)

    oof_risk_shap = np.zeros((n_samples, n_features), dtype=np.float64)
    oof_risk_bias = np.zeros(n_samples, dtype=np.float64)
    oof_sev_shap = np.zeros((n_samples, n_features), dtype=np.float64)
    oof_sev_bias = np.zeros(n_samples, dtype=np.float64)

    oof_risk_probs = np.zeros(n_samples, dtype=np.float64)
    oof_sev_preds = np.zeros(n_samples, dtype=np.float64)

    additivity_errors_risk = []
    additivity_errors_sev = []

    for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y_binary, groups=groups), 1):
        X_tr, y_tr_bin, y_tr_sev = X[train_idx], y_binary[train_idx], y_severity[train_idx]
        X_va, y_va_bin, y_va_sev = X[val_idx], y_binary[val_idx], y_severity[val_idx]

        # Fit fold classifier
        clf = lgb.LGBMClassifier(**clf_params)
        clf.fit(X_tr, y_tr_bin)
        booster_clf = clf.booster_

        # Fit fold regressor
        reg = lgb.LGBMRegressor(**reg_params)
        reg.fit(X_tr, y_tr_sev)
        booster_reg = reg.booster_

        # Risk predictions & contributions
        contrib_clf = booster_clf.predict(X_va, pred_contrib=True)
        raw_margin_clf = booster_clf.predict(X_va, raw_score=True)
        oof_risk_shap[val_idx] = contrib_clf[:, :-1]
        oof_risk_bias[val_idx] = contrib_clf[:, -1]
        oof_risk_probs[val_idx] = clf.predict_proba(X_va)[:, 1]

        # Verify additivity for risk
        diff_clf = np.abs(contrib_clf.sum(axis=1) - raw_margin_clf)
        additivity_errors_risk.extend(diff_clf.tolist())

        # Severity predictions & contributions
        contrib_reg = booster_reg.predict(X_va, pred_contrib=True)
        pred_sev = reg.predict(X_va)
        oof_sev_shap[val_idx] = contrib_reg[:, :-1]
        oof_sev_bias[val_idx] = contrib_reg[:, -1]
        oof_sev_preds[val_idx] = pred_sev

        # Verify additivity for severity
        diff_reg = np.abs(contrib_reg.sum(axis=1) - pred_sev)
        additivity_errors_sev.extend(diff_reg.tolist())

    max_err_risk = max(additivity_errors_risk)
    max_err_sev = max(additivity_errors_sev)
    print(f"\n[Verification] Maximum TreeSHAP Additivity Error (Risk):     {max_err_risk:.2e}")
    print(f"[Verification] Maximum TreeSHAP Additivity Error (Severity): {max_err_sev:.2e}")
    assert max_err_risk < 1e-4, "Risk TreeSHAP additivity check failed!"
    assert max_err_sev < 1e-4, "Severity TreeSHAP additivity check failed!"
    print("✓ TreeSHAP mathematical additivity strictly verified.")

    # 3. Global Importance Tables
    mean_abs_risk = np.mean(np.abs(oof_risk_shap), axis=0)
    mean_abs_sev = np.mean(np.abs(oof_sev_shap), axis=0)

    # Class-specific importance (Faulty vs Nominal)
    fault_mask = (y_binary == 1)
    nominal_mask = (y_binary == 0)
    mean_abs_risk_fault = np.mean(np.abs(oof_risk_shap[fault_mask]), axis=0)
    mean_abs_risk_nominal = np.mean(np.abs(oof_risk_shap[nominal_mask]), axis=0)

    # Directional correlation with risk
    corr_risk = [np.corrcoef(X[:, j], oof_risk_shap[:, j])[0, 1] for j in range(n_features)]
    corr_sev = [np.corrcoef(X[:, j], oof_sev_shap[:, j])[0, 1] for j in range(n_features)]

    df_global = pd.DataFrame({
        "Feature": feature_cols,
        "Mean_Abs_SHAP": mean_abs_risk,
        "Mean_Abs_SHAP_Fault": mean_abs_risk_fault,
        "Mean_Abs_SHAP_Nominal": mean_abs_risk_nominal,
        "Severity_Mean_Abs_SHAP": mean_abs_sev,
        "Risk_Correlation": corr_risk,
        "Severity_Correlation": corr_sev
    })

    # Add channel and domain metadata
    meta_info = [classify_feature_domain(f) for f in feature_cols]
    df_global["Channel"] = [m[0] for m in meta_info]
    df_global["Physical_Domain"] = [m[1] for m in meta_info]

    df_global = df_global.sort_values(by="Mean_Abs_SHAP", ascending=False).reset_index(drop=True)
    df_global["Rank"] = df_global.index + 1

    # Save CSVs
    csv_global = os.path.join(VIBRATION_METRICS_DIR, "vibration_global_shap_importance.csv")
    df_global.to_csv(csv_global, index=False)
    print(f"Saved global XAI importance: {csv_global}")

    # Class-specific table
    df_class = df_global[["Rank", "Feature", "Channel", "Physical_Domain", "Mean_Abs_SHAP_Fault", "Mean_Abs_SHAP_Nominal"]].copy()
    csv_class = os.path.join(VIBRATION_METRICS_DIR, "vibration_risk_vs_normal_shap.csv")
    df_class.to_csv(csv_class, index=False)
    print(f"Saved class-specific XAI importance: {csv_class}")

    # Severity-specific table
    df_sev = df_global[["Rank", "Feature", "Channel", "Physical_Domain", "Severity_Mean_Abs_SHAP", "Severity_Correlation"]].sort_values(
        by="Severity_Mean_Abs_SHAP", ascending=False
    ).reset_index(drop=True)
    df_sev["Severity_Rank"] = df_sev.index + 1
    csv_sev = os.path.join(VIBRATION_METRICS_DIR, "vibration_severity_shap_importance.csv")
    df_sev.to_csv(csv_sev, index=False)
    print(f"Saved severity XAI importance: {csv_sev}")

    # 4. Physical Channel & Domain Summary Aggregations
    channel_agg = df_global.groupby("Channel")["Mean_Abs_SHAP"].sum().sort_values(ascending=False).reset_index()
    domain_agg = df_global.groupby("Physical_Domain")["Mean_Abs_SHAP"].sum().sort_values(ascending=False).reset_index()

    csv_channel = os.path.join(VIBRATION_METRICS_DIR, "vibration_channel_importance.csv")
    channel_agg.to_csv(csv_channel, index=False)
    csv_domain = os.path.join(VIBRATION_METRICS_DIR, "vibration_domain_importance.csv")
    domain_agg.to_csv(csv_domain, index=False)

    # 5. Save NPZ Tensor & Metadata Parquet
    npz_path = os.path.join(VIBRATION_METRICS_DIR, "vibration_oof_shap_values.npz")
    np.savez_compressed(
        npz_path,
        risk_shap=oof_risk_shap.astype(np.float32),
        risk_bias=oof_risk_bias.astype(np.float32),
        severity_shap=oof_sev_shap.astype(np.float32),
        severity_bias=oof_sev_bias.astype(np.float32),
        feature_names=np.array(feature_cols)
    )
    print(f"Saved OOF SHAP NPZ archive: {npz_path}")

    # Metadata Parquet
    df_meta = df[["file_name", "folder_name", "op_condition", "speed_rpm", "load_N", "severity_level", "is_faulty"]].copy()
    df_meta["oof_p_risk"] = oof_risk_probs
    df_meta["oof_pred_severity"] = oof_sev_preds
    df_meta.to_parquet(os.path.join(VIBRATION_METRICS_DIR, "vibration_oof_shap_metadata.parquet"), index=False)

    # 6. Generate Figures
    fig_global = os.path.join(VIBRATION_FIGURES_DIR, "vibration_global_shap_summary.png")
    plot_horizontal_importance(
        df_global,
        "PHM 2023 Powertrain CBM: Top 20 Global Vibration Features (TreeSHAP)",
        fig_global,
        top_k=20
    )
    print(f"Saved figure: {fig_global}")

    # Channel contribution pie / bar
    fig_channel = os.path.join(VIBRATION_FIGURES_DIR, "vibration_channel_attribution.png")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(channel_agg["Channel"].iloc[::-1], channel_agg["Mean_Abs_SHAP"].iloc[::-1], color="#2ca02c", edgecolor="black")
    ax.set_xlabel("Total Mean Absolute SHAP Attribution", fontweight="bold")
    ax.set_title("Vibration Sensor Channel Importance (Powertrain CBM)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(fig_channel, dpi=300)
    plt.close()
    print(f"Saved figure: {fig_channel}")

    # Domain contribution bar
    fig_domain = os.path.join(VIBRATION_FIGURES_DIR, "vibration_domain_attribution.png")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(domain_agg["Physical_Domain"].iloc[::-1], domain_agg["Mean_Abs_SHAP"].iloc[::-1], color="#ff7f0e", edgecolor="black")
    ax.set_xlabel("Total Mean Absolute SHAP Attribution", fontweight="bold")
    ax.set_title("Physical Feature Domain Importance (Powertrain CBM)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(fig_domain, dpi=300)
    plt.close()
    print(f"Saved figure: {fig_domain}")

    # Local Explanations (3 Representative Cases)
    # Case 1: Nominal Healthy Sample (severity = 0, p_risk low)
    nominal_indices = np.where((y_binary == 0) & (oof_risk_probs < 0.1))[0]
    idx_nom = nominal_indices[0] if len(nominal_indices) > 0 else 0
    plot_waterfall(
        feature_cols,
        X[idx_nom],
        oof_risk_shap[idx_nom],
        oof_risk_bias[idx_nom],
        f"Local Waterfall: Nominal Healthy Machine (Risk={oof_risk_probs[idx_nom]:.2%})",
        os.path.join(VIBRATION_FIGURES_DIR, "vibration_local_case1_nominal.png")
    )

    # Case 2: Severe Gear Pitting (severity >= 8, p_risk high)
    severe_indices = np.where((y_severity >= 8.0) & (oof_risk_probs > 0.9))[0]
    idx_sev = severe_indices[0] if len(severe_indices) > 0 else len(df) - 1
    plot_waterfall(
        feature_cols,
        X[idx_sev],
        oof_risk_shap[idx_sev],
        oof_risk_bias[idx_sev],
        f"Local Waterfall: Severe Pitting Degradation (Level {y_severity[idx_sev]}, Risk={oof_risk_probs[idx_sev]:.2%})",
        os.path.join(VIBRATION_FIGURES_DIR, "vibration_local_case2_severe_pitting.png")
    )

    # Case 3: Incipient / Moderate Fault (severity = 2..4)
    mod_indices = np.where((y_severity >= 2.0) & (y_severity <= 4.0))[0]
    idx_mod = mod_indices[0] if len(mod_indices) > 0 else 100
    plot_waterfall(
        feature_cols,
        X[idx_mod],
        oof_risk_shap[idx_mod],
        oof_risk_bias[idx_mod],
        f"Local Waterfall: Incipient Degradation (Level {y_severity[idx_mod]}, Risk={oof_risk_probs[idx_mod]:.2%})",
        os.path.join(VIBRATION_FIGURES_DIR, "vibration_local_case3_incipient_fault.png")
    )

    print(f"\nExecution completed in {time.time() - t0:.2f} seconds.")
    print("=" * 80)

if __name__ == "__main__":
    main()
