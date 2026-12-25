"""
Generate Local SHAP Explanations for Representative Operational Cases
Project: SmartMine Edge AI-CPS for Optimization of Mining Machinery and Resources
Module: Predictive Maintenance (PHM 2022 Rock Drill)

Produces publication-grade waterfall / contribution plots for:
1. Case 1: Nominal Rock Drill Cycle (Class 1: NF) - High Confidence Correct
2. Case 2: Severe Damper Fault (Class 7: DO_LG) - Correct Detection
3. Case 3: Damper Flow Starvation (Class 8: LO_DF) - Correct Detection
4. Case 4: Ambiguous Hydraulic State (Class 7 misclassified as Class 8)
5. Case 5: Ambiguous Hydraulic State (Class 8 misclassified as Class 7)
6. Case 6: Nominal False Alarm (Class 1 misclassified as Fault)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def plot_custom_waterfall(feature_names, feat_vals, shap_vals_sample, base_val, title, out_path, top_k=10):
    """
    Creates a clean, robust horizontal waterfall/contribution bar chart for a local sample.
    """
    sorted_indices = np.argsort(np.abs(shap_vals_sample))[::-1][:top_k]
    sorted_indices = sorted_indices[::-1] # ascending for horizontal bars

    sub_names = [feature_names[i] for i in sorted_indices]
    sub_shap = [shap_vals_sample[i] for i in sorted_indices]
    sub_vals = [feat_vals[i] for i in sorted_indices]

    labels = [f"{n}\n(= {v:.3g})" for n, v in zip(sub_names, sub_vals)]
    colors = ['#2ca02c' if s >= 0 else '#d62728' for s in sub_shap]

    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(labels, sub_shap, color=colors, edgecolor='black', linewidth=0.7, alpha=0.88)

    ax.axvline(0, color='black', linewidth=0.8, linestyle='--')
    ax.set_xlabel("SHAP Value (Contribution to Class Margin)", fontweight='bold', fontsize=10)
    ax.set_title(title, fontweight='bold', fontsize=11, pad=12)

    for b, s in zip(bars, sub_shap):
        offset = 0.02 if s >= 0 else -0.02
        ha = 'left' if s >= 0 else 'right'
        ax.text(s + offset, b.get_y() + b.get_height()/2, f"{s:+.3f}",
                va='center', ha=ha, fontsize=8, fontweight='bold')

    max_extent = max(abs(min(sub_shap)), abs(max(sub_shap))) * 1.35
    if max_extent == 0:
        max_extent = 1.0
    ax.set_xlim(-max_extent, max_extent)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.savefig(out_path.replace('.png', '.pdf'))
    plt.close()

def main():
    print("=" * 70)
    print("SMARTMINE PM: GENERATING LOCAL SHAP EXPLANATIONS")
    print("=" * 70)

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = os.path.join(base_dir, "results")
    figures_local = os.path.join(base_dir, "figures", "local_explanations")
    os.makedirs(figures_local, exist_ok=True)

    npz_path = os.path.join(results_dir, "oof_shap_values.npz")
    meta_path = os.path.join(results_dir, "oof_shap_metadata.parquet")

    data = np.load(npz_path, allow_pickle=True)
    shap_vals = data['shap_values'] # (34045, 54, 11)
    feature_names = list(data['feature_names'])
    class_names = list(data['class_names'])
    df_meta = pd.read_parquet(meta_path)

    # Load feature matrix for actual values
    data_feat_path = os.path.join(base_dir, "..", "..", "..", "data", "processed", "pm", "phm_rock_drill", "phm_rock_drill_features.parquet")
    df_features = pd.read_parquet(data_feat_path)
    X_vals = df_features[feature_names].values

    # Find representative cases
    # Case 1: Nominal Correct (Class 1, Pred 1)
    c1_correct = df_meta[(df_meta['actual_label'] == 1) & (df_meta['predicted_label'] == 1)]
    c1_idx = c1_correct.index[0]

    # Case 2: Class 7 Correct (DO_LG, Pred 7)
    c7_correct = df_meta[(df_meta['actual_label'] == 7) & (df_meta['predicted_label'] == 7)]
    c7_idx = c7_correct.index[0]

    # Case 3: Class 8 Correct (LO_DF, Pred 8)
    c8_correct = df_meta[(df_meta['actual_label'] == 8) & (df_meta['predicted_label'] == 8)]
    c8_idx = c8_correct.index[0]

    # Case 4: Class 7 Confused as Class 8 (True 7, Pred 8)
    c7_as_8 = df_meta[(df_meta['actual_label'] == 7) & (df_meta['predicted_label'] == 8)]
    c7_8_idx = c7_as_8.index[0] if len(c7_as_8) > 0 else None

    # Case 5: Class 8 Confused as Class 7 (True 8, Pred 7)
    c8_as_7 = df_meta[(df_meta['actual_label'] == 8) & (df_meta['predicted_label'] == 7)]
    c8_7_idx = c8_as_7.index[0] if len(c8_as_7) > 0 else None

    # Case 6: Nominal Misclassified (True 1, Pred != 1)
    c1_misclass = df_meta[(df_meta['actual_label'] == 1) & (df_meta['predicted_label'] != 1)]
    c1_misc_idx = c1_misclass.index[0] if len(c1_misclass) > 0 else None

    cases = [
        ("Case 1: Nominal Cycle (Class 1: NF) - High Confidence Correct", c1_idx, 0, "case1_nominal_correct.png"),
        ("Case 2: Damper Orifice Fault (Class 7: DO_LG) - Correct Detection", c7_idx, 6, "case2_damper_orifice_correct.png"),
        ("Case 3: Low Damper Flow Fault (Class 8: LO_DF) - Correct Detection", c8_idx, 7, "case3_damper_flow_correct.png"),
    ]
    if c7_8_idx is not None:
        cases.append(("Case 4: Damper Orifice Misclassified as Low Damper Flow (True 7 -> Pred 8)", c7_8_idx, 7, "case4_class7_confused_as_class8.png"))
    if c8_7_idx is not None:
        cases.append(("Case 5: Low Damper Flow Misclassified as Damper Orifice (True 8 -> Pred 7)", c8_7_idx, 6, "case5_class8_confused_as_class7.png"))
    if c1_misc_idx is not None:
        cases.append((f"Case 6: Nominal False Alarm (True 1 -> Pred {df_meta.loc[c1_misc_idx, 'predicted_label']})", c1_misc_idx, int(df_meta.loc[c1_misc_idx, 'predicted_label'])-1, "case6_nominal_false_alarm.png"))

    case_metadata = []
    for title, sample_i, class_i, fname in cases:
        out_f = os.path.join(figures_local, fname)
        plot_custom_waterfall(
            feature_names=feature_names,
            feat_vals=X_vals[sample_i],
            shap_vals_sample=shap_vals[sample_i, :, class_i],
            base_val=0.0,
            title=title,
            out_path=out_f,
            top_k=10
        )
        print(f"Generated case study: {out_f}")
        case_metadata.append({
            'case_name': title,
            'cycle_id': df_meta.loc[sample_i, 'cycle_id'],
            'machine_individual': df_meta.loc[sample_i, 'individual'],
            'fold': df_meta.loc[sample_i, 'fold'],
            'true_class': df_meta.loc[sample_i, 'actual_label'],
            'pred_class': df_meta.loc[sample_i, 'predicted_label'],
            'plot_file': fname
        })

    df_cases = pd.DataFrame(case_metadata)
    cases_tbl_path = os.path.join(base_dir, "tables", "local_case_studies.csv")
    df_cases.to_csv(cases_tbl_path, index=False)
    print(f"Saved local case studies table: {cases_tbl_path}")

if __name__ == "__main__":
    main()
