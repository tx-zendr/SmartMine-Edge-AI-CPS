"""
03_evaluate_pm_models.py
Evaluates out-of-fold predictions from GroupKFold baseline modeling:
1. Calculates per-class precision, recall, F1, and support for the top candidate models.
2. Generates normalized and unnormalized confusion matrices for both Random Forest and XGBoost.
3. Generates comparative bar chart (Macro F1, Accuracy, Balanced Accuracy with error bars).
4. Saves all figures to models/predictive_maintenance/phm_rock_drill/figures/
   and tables to models/predictive_maintenance/phm_rock_drill/results/
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

import sys
from pathlib import Path

from config import ROCK_DRILL_METRICS_DIR, ROCK_DRILL_FIGURES_DIR, ROCK_DRILL_PREDICTIONS_DIR
OUT_RESULTS = str(ROCK_DRILL_METRICS_DIR)
OUT_FIGS = str(ROCK_DRILL_FIGURES_DIR)
OUT_PRED = str(ROCK_DRILL_PREDICTIONS_DIR)

os.makedirs(OUT_RESULTS, exist_ok=True)
os.makedirs(OUT_FIGS, exist_ok=True)
os.makedirs(OUT_PRED, exist_ok=True)

CLASS_NAMES = [
    "1: NF", "2: T", "3: A", "4: B", "5: R", "6: S",
    "7: D", "8: Q", "9: V", "10: O", "11: C"
]

def main():
    print("--- 03: EVALUATING PM OUT-OF-FOLD PREDICTIONS ---")
    oof_path = os.path.join(OUT_PRED, "oof_predictions.csv")
    if not os.path.exists(oof_path):
        oof_path = os.path.join(OUT_RESULTS, "oof_predictions.csv")
    comp_path = os.path.join(OUT_RESULTS, "model_comparison.csv")

    if not os.path.exists(oof_path):
        print(f"OOF predictions file not found: {oof_path}")
        return

    df_oof = pd.read_csv(oof_path)
    y_true = df_oof["fault_label"].values

    # 1. Per-Class Performance Table for Random Forest and XGBoost
    models_to_eval = ["pred_random_forest", "pred_xgboost", "pred_logistic_regression"]

    for m_col in models_to_eval:
        m_name = m_col.replace("pred_", "")
        y_pred = df_oof[m_col].values

        report_dict = classification_report(
            y_true, y_pred, labels=list(range(1, 12)),
            target_names=CLASS_NAMES, output_dict=True, zero_division=0
        )

        per_class_rows = []
        for i, c_name in enumerate(CLASS_NAMES, 1):
            per_class_rows.append({
                "class_id": i,
                "fault_name": c_name,
                "precision": round(report_dict[c_name]["precision"], 4),
                "recall": round(report_dict[c_name]["recall"], 4),
                "f1_score": round(report_dict[c_name]["f1-score"], 4),
                "support": int(report_dict[c_name]["support"])
            })
        df_pc = pd.DataFrame(per_class_rows)
        pc_csv = os.path.join(OUT_RESULTS, f"per_class_metrics_{m_name}.csv")
        df_pc.to_csv(pc_csv, index=False)
        print(f"Saved per-class metrics for {m_name} to: {pc_csv}")

        # 2. Aggregated Out-Of-Fold Confusion Matrix
        cm = confusion_matrix(y_true, y_pred, labels=list(range(1, 12)))
        cm_norm = cm.astype("float") / (cm.sum(axis=1)[:, np.newaxis] + 1e-12)

        plt.figure(figsize=(10, 8.5))
        sns.heatmap(
            cm_norm, annot=True, fmt=".2f", cmap="Blues",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
            cbar=True, vmin=0, vmax=1
        )
        plt.xlabel("Predicted Fault Class", fontsize=11, fontweight="bold")
        plt.ylabel("True Fault Class", fontsize=11, fontweight="bold")
        plt.title(f"Aggregated Out-Of-Fold Normalized Confusion Matrix: {m_name.replace('_', ' ').title()}", fontsize=12, fontweight="bold")
        plt.tight_layout()
        fig_path = os.path.join(OUT_FIGS, f"aggregated_confusion_matrix_{m_name}.png")
        plt.savefig(fig_path, dpi=200)
        plt.close()
        print(f"Saved confusion matrix plot: {fig_path}")

    # 3. Model Comparison Bar Chart
    if os.path.exists(comp_path):
        df_comp = pd.read_csv(comp_path)
        plt.figure(figsize=(10, 5.5))
        x = np.arange(len(df_comp))
        width = 0.25

        plt.bar(x - width, df_comp["macro_f1_mean"], width, yerr=df_comp["macro_f1_std"], capsize=4, label="Macro F1 (Primary)", color="#1f77b4", alpha=0.85, edgecolor="black")
        plt.bar(x, df_comp["balanced_accuracy_mean"], width, yerr=df_comp["balanced_accuracy_std"], capsize=4, label="Balanced Accuracy", color="#2ca02c", alpha=0.85, edgecolor="black")
        plt.bar(x + width, df_comp["accuracy_mean"], width, yerr=df_comp["accuracy_std"], capsize=4, label="Accuracy", color="#ff7f0e", alpha=0.85, edgecolor="black")

        plt.xticks(x, [m.replace("_", "\n") for m in df_comp["model"]], fontsize=10, fontweight="bold")
        plt.ylabel("Metric Score across 5 GroupKFold Folds", fontsize=11)
        plt.title("PHM 2022 Rock Drill: 5-Fold GroupKFold Baseline Model Performance Comparison", fontsize=12, fontweight="bold")
        plt.ylim(0.0, 1.05)
        plt.grid(axis="y", linestyle="--", alpha=0.6)
        plt.legend(loc="upper left")
        plt.tight_layout()

        comp_fig_path = os.path.join(OUT_FIGS, "model_comparison.png")
        plt.savefig(comp_fig_path, dpi=200)
        plt.close()
        print(f"Saved model comparison plot: {comp_fig_path}")

if __name__ == "__main__":
    main()
