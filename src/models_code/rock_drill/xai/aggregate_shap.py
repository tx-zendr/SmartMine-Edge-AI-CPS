"""
Aggregate Out-Of-Fold (OOF) SHAP Values for PM XGBoost Classifier
Project: SmartMine Edge AI-CPS for Optimization of Mining Machinery and Resources
Module: Predictive Maintenance (PHM 2022 Rock Drill)

Zero Leakage: All computations use strictly out-of-fold validation SHAP values.
"""

import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

def main():
    print("=" * 70)
    print("SMARTMINE PM: AGGREGATING OUT-OF-FOLD SHAP VALUES")
    print("=" * 70)

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = os.path.join(base_dir, "results")
    tables_dir = os.path.join(base_dir, "tables")
    os.makedirs(tables_dir, exist_ok=True)

    npz_path = os.path.join(results_dir, "oof_shap_values.npz")
    meta_path = os.path.join(results_dir, "oof_shap_metadata.parquet")

    if not os.path.exists(npz_path) or not os.path.exists(meta_path):
        raise FileNotFoundError(f"Missing SHAP results at {npz_path} or {meta_path}. Run generate_oof_shap.py first.")

    print(f"Loading SHAP array from: {npz_path}")
    data = np.load(npz_path, allow_pickle=True)
    shap_vals = data['shap_values'] # shape: (34045, 54, 11)
    feature_names = list(data['feature_names'])
    class_names = list(data['class_names'])

    print(f"Loading metadata from: {meta_path}")
    df_meta = pd.read_parquet(meta_path)
    print(f"Loaded: samples={shap_vals.shape[0]}, features={shap_vals.shape[1]}, classes={shap_vals.shape[2]}")

    # Identify frequency vs time domain features
    # Frequency features: spec_centroid, spec_bandwidth, dom_freq, band_0_2k, band_2_5k, band_5_10k, band_10_25k (7 per channel = 21 features)
    # Time features: mean, std, rms, min, max, ptp, median, skew, kurt, crest, shape (11 per channel = 33 features)
    def get_domain(f):
        return 'Frequency' if any(k in f for k in ['spec_', 'band_', 'dom_freq']) else 'Time'

    # 1. Global Feature Attribution (mean absolute SHAP across all samples and classes)
    global_mean_abs = np.mean(np.abs(shap_vals), axis=(0, 2))
    global_std_abs = np.std(np.mean(np.abs(shap_vals), axis=2), axis=0)

    # Class-specific mean absolute SHAP (11, 54)
    class_mean_abs = np.mean(np.abs(shap_vals), axis=0).T

    df_global = pd.DataFrame({
        'feature': feature_names,
        'mean_abs_shap': global_mean_abs,
        'std_abs_shap': global_std_abs,
        'channel': [f.split('_')[0] for f in feature_names],
        'domain': [get_domain(f) for f in feature_names]
    })
    df_global['importance_rank'] = df_global['mean_abs_shap'].rank(ascending=False, method='min').astype(int)
    df_global['attribution_pct'] = (df_global['mean_abs_shap'] / df_global['mean_abs_shap'].sum()) * 100.0
    df_global['cumulative_pct'] = df_global.sort_values('mean_abs_shap', ascending=False)['attribution_pct'].cumsum()
    df_global = df_global.sort_values('importance_rank').reset_index(drop=True)

    global_path = os.path.join(tables_dir, "global_shap_summary.csv")
    df_global.to_csv(global_path, index=False)
    print(f"Saved global SHAP summary: {global_path}")
    print("\nTop 10 Most Attributed Features Globally:")
    print(df_global[['importance_rank', 'feature', 'channel', 'domain', 'mean_abs_shap', 'attribution_pct', 'cumulative_pct']].head(10).to_string(index=False))

    # 2. Per-Class Feature Attribution
    class_dfs = []
    for c_idx, c_name in enumerate(class_names):
        c_vals = class_mean_abs[c_idx]
        c_df = pd.DataFrame({
            'fault_class': c_name,
            'class_index': c_idx + 1,
            'feature': feature_names,
            'mean_abs_shap': c_vals,
            'channel': [f.split('_')[0] for f in feature_names],
            'domain': [get_domain(f) for f in feature_names]
        })
        c_df['class_rank'] = c_df['mean_abs_shap'].rank(ascending=False, method='min').astype(int)
        c_df['attribution_pct'] = (c_df['mean_abs_shap'] / c_df['mean_abs_shap'].sum()) * 100.0
        class_dfs.append(c_df)

    df_class_all = pd.concat(class_dfs, ignore_index=True)
    class_summary_path = os.path.join(tables_dir, "class_shap_summary.csv")
    df_class_all.to_csv(class_summary_path, index=False)
    print(f"Saved class SHAP summary: {class_summary_path}")

    # 3. Fold-Wise Stability Analysis
    unique_folds = sorted(df_meta['fold'].unique())
    fold_imp = {}
    fold_ranks = {}

    for fld in unique_folds:
        mask = (df_meta['fold'] == fld).values
        fold_shap = shap_vals[mask]
        fold_mean_abs = np.mean(np.abs(fold_shap), axis=(0, 2))
        fold_imp[fld] = fold_mean_abs
        fold_ranks[fld] = pd.Series(fold_mean_abs).rank(ascending=False, method='min').values

    # Pairwise Spearman Correlation
    spearman_mat = np.zeros((len(unique_folds), len(unique_folds)))
    for i, f1 in enumerate(unique_folds):
        for j, f2 in enumerate(unique_folds):
            rho, _ = spearmanr(fold_imp[f1], fold_imp[f2])
            spearman_mat[i, j] = rho

    held_out_machines = [df_meta[df_meta['fold'] == fld]['individual'].iloc[0] for fld in unique_folds]
    fold_names = [f"Fold {fld} (Ind {m})" for fld, m in zip(unique_folds, held_out_machines)]

    df_spearman = pd.DataFrame(spearman_mat, index=fold_names, columns=fold_names)
    spearman_path = os.path.join(tables_dir, "fold_pairwise_spearman.csv")
    df_spearman.to_csv(spearman_path)
    print(f"Saved fold pairwise Spearman correlations: {spearman_path}")
    print("\nPairwise Spearman Correlation Matrix Across Held-Out Machines:")
    print(df_spearman.to_string())

    # Fold stability table per feature
    stability_dict = {'feature': feature_names}
    for fld, m in zip(unique_folds, held_out_machines):
        stability_dict[f'fold_{fld}_mean_abs_shap'] = fold_imp[fld]
        stability_dict[f'fold_{fld}_rank'] = fold_ranks[fld].astype(int)

    df_stability = pd.DataFrame(stability_dict)
    rank_cols = [f'fold_{fld}_rank' for fld in unique_folds]
    df_stability['mean_rank'] = df_stability[rank_cols].mean(axis=1)
    df_stability['std_rank'] = df_stability[rank_cols].std(axis=1)
    df_stability['min_rank'] = df_stability[rank_cols].min(axis=1)
    df_stability['max_rank'] = df_stability[rank_cols].max(axis=1)
    df_stability = df_stability.sort_values('mean_rank').reset_index(drop=True)

    stability_path = os.path.join(tables_dir, "fold_shap_stability.csv")
    df_stability.to_csv(stability_path, index=False)
    print(f"Saved fold stability table: {stability_path}")

    # 4. Channel Attribution
    channel_summary = []
    for ch in ['pin', 'pdmp', 'po']:
        ch_features = [f for f in feature_names if f.startswith(ch + '_')]
        ch_indices = [feature_names.index(f) for f in ch_features]
        ch_shap_sum = global_mean_abs[ch_indices].sum()
        ch_shap_mean = global_mean_abs[ch_indices].mean()
        channel_summary.append({
            'channel': ch,
            'sensor_description': 'Inlet dynamic pressure (pin)' if ch == 'pin' else ('Damper chamber pressure (pdmp)' if ch == 'pdmp' else 'Return dynamic pressure (po)'),
            'feature_count': len(ch_features),
            'total_abs_shap': ch_shap_sum,
            'mean_abs_shap_per_feature': ch_shap_mean,
            'attribution_pct': (ch_shap_sum / global_mean_abs.sum()) * 100.0
        })

    df_channel = pd.DataFrame(channel_summary)
    df_channel = df_channel.sort_values('total_abs_shap', ascending=False).reset_index(drop=True)
    ch_path = os.path.join(tables_dir, "channel_attribution.csv")
    df_channel.to_csv(ch_path, index=False)
    print(f"\nSaved channel attribution: {ch_path}")
    print(df_channel.to_string(index=False))

    # 5. Feature Family (Domain) Attribution
    time_features = [f for f in feature_names if get_domain(f) == 'Time']
    freq_features = [f for f in feature_names if get_domain(f) == 'Frequency']

    t_indices = [feature_names.index(f) for f in time_features]
    f_indices = [feature_names.index(f) for f in freq_features]

    t_sum = global_mean_abs[t_indices].sum()
    f_sum = global_mean_abs[f_indices].sum()

    df_domain = pd.DataFrame([
        {
            'domain': 'Time-Domain Statistics',
            'feature_count': len(time_features),
            'total_abs_shap': t_sum,
            'mean_abs_shap_per_feature': global_mean_abs[t_indices].mean(),
            'attribution_pct': (t_sum / global_mean_abs.sum()) * 100.0
        },
        {
            'domain': 'Frequency-Domain / Spectral',
            'feature_count': len(freq_features),
            'total_abs_shap': f_sum,
            'mean_abs_shap_per_feature': global_mean_abs[f_indices].mean(),
            'attribution_pct': (f_sum / global_mean_abs.sum()) * 100.0
        }
    ])
    domain_path = os.path.join(tables_dir, "feature_family_attribution.csv")
    df_domain.to_csv(domain_path, index=False)
    print(f"\nSaved feature family attribution: {domain_path}")
    print(df_domain.to_string(index=False))

    # 6. Confusion Attribution: Class 7 (Damper orifice larger) vs Class 8 (Low damper flow)
    c7_idx = 6
    c8_idx = 7

    mask_7_or_8 = df_meta['actual_label'].isin([7, 8]).values
    meta_78 = df_meta[mask_7_or_8].copy().reset_index(drop=True)
    shap_78 = shap_vals[mask_7_or_8]

    shap_diff_7_minus_8 = shap_78[:, :, c7_idx] - shap_78[:, :, c8_idx]

    subgroups = {
        'True7_Pred7': (meta_78['actual_label'] == 7) & (meta_78['predicted_label'] == 7),
        'True7_Pred8': (meta_78['actual_label'] == 7) & (meta_78['predicted_label'] == 8),
        'True8_Pred8': (meta_78['actual_label'] == 8) & (meta_78['predicted_label'] == 8),
        'True8_Pred7': (meta_78['actual_label'] == 8) & (meta_78['predicted_label'] == 7)
    }

    confusion_records = []
    for feat_i, feat_n in enumerate(feature_names):
        rec = {'feature': feat_n, 'channel': feat_n.split('_')[0]}
        for g_name, g_mask in subgroups.items():
            if g_mask.sum() > 0:
                rec[f'{g_name}_mean_shap_diff'] = np.mean(shap_diff_7_minus_8[g_mask.values, feat_i])
            else:
                rec[f'{g_name}_mean_shap_diff'] = 0.0
        mean_diff_true7 = np.mean(shap_diff_7_minus_8[(meta_78['actual_label'] == 7).values, feat_i])
        mean_diff_true8 = np.mean(shap_diff_7_minus_8[(meta_78['actual_label'] == 8).values, feat_i])
        rec['overall_separation_power'] = abs(mean_diff_true7 - mean_diff_true8)
        confusion_records.append(rec)

    df_confusion = pd.DataFrame(confusion_records)
    df_confusion = df_confusion.sort_values('overall_separation_power', ascending=False).reset_index(drop=True)
    df_confusion['discrimination_rank'] = np.arange(1, len(df_confusion) + 1)

    confusion_path = os.path.join(tables_dir, "confusion_shap_attribution.csv")
    df_confusion.to_csv(confusion_path, index=False)
    print(f"\nSaved confusion attribution: {confusion_path}")
    print("Top 10 Features Discriminating Class 7 vs Class 8:")
    print(df_confusion[['discrimination_rank', 'feature', 'channel', 'overall_separation_power', 'True7_Pred7_mean_shap_diff', 'True8_Pred8_mean_shap_diff']].head(10).to_string(index=False))

    print("\nSHAP Aggregation Completed Successfully.")

if __name__ == "__main__":
    main()
