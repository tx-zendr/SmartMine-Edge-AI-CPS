"""
generate_oof_shap.py
Strictly Leakage-Free Out-Of-Fold TreeSHAP Generation for PHM 2022 Rock Drill XGBoost Classifier.
1. Reconstructs the exact 5-Fold GroupKFold partitioning (grouped by 'individual').
2. For each fold:
   - Fits XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42) on training individuals only.
   - Predicts class probabilities for held-out individual samples.
   - Computes exact TreeSHAP values ONLY for held-out individual samples using shap.TreeExplainer.
3. Saves:
   - Compressed NumPy archive of OOF SHAP array (34045, 54, 11) -> xai/.../results/oof_shap_values.npz
   - OOF metadata dataframe with predictions, probabilities, confidence, correctness -> xai/.../results/oof_shap_metadata.parquet
   - Verification summary table -> xai/.../tables/shap_dataset_validation.csv
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, accuracy_score

PROCESSED_PQ = r"data/processed/pm/phm_rock_drill\phm_rock_drill_features.parquet"
XAI_RESULTS = r"models/model_output/xai_tensors/rock_drill"
XAI_TABLES = r"models/model_output/metrics/rock_drill"
os.makedirs(XAI_RESULTS, exist_ok=True)
os.makedirs(XAI_TABLES, exist_ok=True)

CLASS_MAP = {
    1: "NF_NoFault",
    2: "T_ThickerDrillSteel",
    3: "A_ASealMissing",
    4: "B_BSealMissing",
    5: "R_DamagedReturnAccum",
    6: "S_LongerDrillSteel",
    7: "D_DamperOrificeLarger",
    8: "Q_LowDamperFlow",
    9: "V_ValveWearFlat",
    10: "O_ControlOutletOrificeLarger",
    11: "C_LowChargeHPAccum"
}

def main():
    t0 = time.time()
    print("=== 01: GENERATING OUT-OF-FOLD TREESHAP EXPLANATIONS ===")
    print(f"Python: {sys.version.split()[0]} | XGBoost: 3.1.2 | SHAP: 0.50.0")

    df = pd.read_parquet(PROCESSED_PQ)
    meta_cols = ["cycle_id", "individual", "cycle_idx", "raw_length", "fault_label", "fault_name"]
    feature_cols = [c for c in df.columns if c not in meta_cols]

    X = df[feature_cols].values.astype(np.float32)
    y = df["fault_label"].values # 1..11
    y_xgb = y - 1 # 0..10
    groups = df["individual"].values
    cycle_ids = df["cycle_id"].values

    n_samples, n_features = X.shape
    n_classes = 11
    print(f"Dataset: {n_samples} cycles, {n_features} features, {n_classes} classes, 5 machine individuals.")

    # Pre-allocate OOF arrays
    # SHAP shape for multiclass in shap 0.50.0 + xgboost is (n_samples, n_features, n_classes)
    oof_shap_values = np.zeros((n_samples, n_features, n_classes), dtype=np.float32)
    oof_probs = np.zeros((n_samples, n_classes), dtype=np.float32)
    oof_preds = np.zeros(n_samples, dtype=np.int32)
    oof_folds = np.zeros(n_samples, dtype=np.int32)

    gkf = GroupKFold(n_splits=5)
    splits_summary = []

    for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups=groups), 1):
        f_t0 = time.time()
        val_ind = np.unique(groups[val_idx])[0]
        train_inds = sorted(list(np.unique(groups[train_idx])))

        # Verify strict disjointness
        assert val_ind not in train_inds, f"Data leakage in Fold {fold}!"

        print(f"\n--- Fold {fold}/5: Held-out Individual '{val_ind}' ({len(val_idx)} cycles) ---")
        print(f"    Train Individuals: {train_inds} ({len(train_idx)} cycles)")

        X_tr, y_tr = X[train_idx], y_xgb[train_idx]
        X_val = X[val_idx]

        # Train identical baseline XGBoost configuration
        clf = XGBClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            eval_metric="mlogloss", random_state=42, n_jobs=-1, tree_method="hist"
        )
        clf.fit(X_tr, y_tr)

        # Predict on held-out samples
        probs = clf.predict_proba(X_val)
        preds = np.argmax(probs, axis=1) + 1 # 1..11

        oof_probs[val_idx] = probs
        oof_preds[val_idx] = preds
        oof_folds[val_idx] = fold

        f1 = f1_score(y[val_idx], preds, average="macro")
        acc = accuracy_score(y[val_idx], preds)
        print(f"    Validation Fold {fold} Macro F1: {f1:.4f} | Accuracy: {acc:.4f}")

        # Compute TreeSHAP values for held-out samples ONLY
        print(f"    Computing TreeSHAP values for {len(val_idx)} held-out cycles...")
        explainer = shap.TreeExplainer(clf)
        shap_raw = explainer.shap_values(X_val)

        # Verify and align dimensions
        if isinstance(shap_raw, list):
            # list of length n_classes, each element is (n_val, n_features)
            shap_arr = np.stack(shap_raw, axis=-1)
        elif isinstance(shap_raw, np.ndarray):
            shap_arr = shap_raw
        else:
            shap_arr = shap_raw.values

        print(f"    Fold {fold} TreeSHAP output shape: {shap_arr.shape}")
        assert shap_arr.shape == (len(val_idx), n_features, n_classes), f"Unexpected shape {shap_arr.shape}"

        oof_shap_values[val_idx] = shap_arr.astype(np.float32)

        f_elapsed = time.time() - f_t0
        print(f"    Fold {fold} complete in {f_elapsed:.1f} s")

        splits_summary.append({
            "fold": fold,
            "held_out_individual": val_ind,
            "train_individuals": ",".join(train_inds),
            "val_cycles": len(val_idx),
            "macro_f1": round(f1, 4),
            "accuracy": round(acc, 4),
            "runtime_sec": round(f_elapsed, 1)
        })

    print(f"\nAll 5 folds completed in {time.time() - t0:.1f} s. Saving artifacts...")

    # 1. Save compressed OOF SHAP array
    npz_out = os.path.join(XAI_RESULTS, "oof_shap_values.npz")
    np.savez_compressed(
        npz_out,
        shap_values=oof_shap_values, # (34045, 54, 11)
        feature_names=np.array(feature_cols),
        class_names=np.array([CLASS_MAP[i] for i in range(1, 12)])
    )
    print(f"Saved OOF SHAP array to: {npz_out} ({os.path.getsize(npz_out) / (1024*1024):.1f} MB)")

    # 2. Save OOF metadata and predictions
    prob_cols = [f"prob_class_{i}" for i in range(1, 12)]
    df_oof_meta = pd.DataFrame({
        "cycle_id": cycle_ids,
        "individual": groups,
        "fold": oof_folds,
        "actual_label": y,
        "actual_name": [CLASS_MAP[v] for v in y],
        "predicted_label": oof_preds,
        "predicted_name": [CLASS_MAP[v] for v in oof_preds],
        "is_correct": (y == oof_preds),
        "prediction_confidence": np.max(oof_probs, axis=1),
        "second_highest_prob": np.sort(oof_probs, axis=1)[:, -2],
        "confidence_margin": np.max(oof_probs, axis=1) - np.sort(oof_probs, axis=1)[:, -2]
    })
    for i, col in enumerate(prob_cols):
        df_oof_meta[col] = oof_probs[:, i]

    meta_pq = os.path.join(XAI_RESULTS, "oof_shap_metadata.parquet")
    meta_csv = os.path.join(XAI_RESULTS, "oof_shap_metadata.csv")
    df_oof_meta.to_parquet(meta_pq, index=False)
    df_oof_meta.to_csv(meta_csv, index=False)
    print(f"Saved OOF metadata to:\n  -> {meta_pq}\n  -> {meta_csv}")

    # 3. Save validation & splits summary table
    df_splits = pd.DataFrame(splits_summary)
    splits_csv = os.path.join(XAI_TABLES, "groupkfold_held_out_machines.csv")
    df_splits.to_csv(splits_csv, index=False)
    print(f"Saved held-out machine table to: {splits_csv}")

    # 4. Save validation table
    val_table = pd.DataFrame([{
        "dataset_name": "PHM 2022 Rock Drill Feature Matrix",
        "total_cycles_explained": n_samples,
        "predictive_features_count": n_features,
        "classes_count": n_classes,
        "machine_individuals_count": 5,
        "evaluation_scheme": "5-Fold GroupKFold (Strictly Held-Out)",
        "shap_array_shape": f"{oof_shap_values.shape[0]} x {oof_shap_values.shape[1]} x {oof_shap_values.shape[2]}",
        "shap_value_type": "TreeSHAP (shap.TreeExplainer)",
        "python_version": sys.version.split()[0],
        "xgboost_version": "3.1.2",
        "shap_version": "0.50.0",
        "zero_leakage_verified": True
    }])
    val_csv = os.path.join(XAI_TABLES, "shap_dataset_validation.csv")
    val_table.to_csv(val_csv, index=False)
    print(f"Saved validation audit table to: {val_csv}")
    print("OOF TreeSHAP generation complete!")

if __name__ == "__main__":
    main()
