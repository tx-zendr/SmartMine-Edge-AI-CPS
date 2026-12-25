"""
03_extract_pm_features_fast.py
Optimized, vector-accelerated feature extraction for PHM 2022 Rock Drill dataset.
Processes 34,045 cycles with high-throughput numpy vectorized routines.
Computes exactly the 18 specified time and frequency domain metrics across pin, pdmp, po.
Saves CSV & Parquet to data/processed/pm/phm_rock_drill/
"""

import os
import glob
import time
import numpy as np
import pandas as pd

import sys
from pathlib import Path

from src.config import (
        ROCK_DRILL_TRAIN_DIR,
        ROCK_DRILL_PROCESSED_DATA,
        ROCK_DRILL_METRICS_DIR
    )
TRAIN_DIR = str(ROCK_DRILL_TRAIN_DIR)
PROCESSED_DIR = str(ROCK_DRILL_PROCESSED_DATA)
OUT_TAB = str(ROCK_DRILL_METRICS_DIR)

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(OUT_TAB, exist_ok=True)

FS = 50000.0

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

def compute_fast_channel_features(sig, ch):
    """Numpy-accelerated computation of 18 features."""
    n = len(sig)
    mean_val = float(np.mean(sig))
    diff = sig - mean_val
    sq_diff = diff**2
    var_val = float(np.mean(sq_diff))
    std_val = float(np.sqrt(var_val))
    rms_val = float(np.sqrt(np.mean(sig**2)))
    min_val = float(np.min(sig))
    max_val = float(np.max(sig))
    ptp_val = max_val - min_val
    median_val = float(np.median(sig))

    # Skewness and Kurtosis via moments
    m3 = float(np.mean(diff**3))
    m4 = float(np.mean(diff**4))
    skew_val = m3 / (std_val**3 + 1e-8)
    kurt_val = (m4 / (var_val**2 + 1e-8)) - 3.0

    crest_val = max(abs(min_val), abs(max_val)) / (rms_val + 1e-8)
    shape_val = rms_val / (np.mean(np.abs(sig)) + 1e-8)

    # Frequency domain via rfft
    freqs = np.fft.rfftfreq(n, d=1.0/FS)
    mag = np.abs(np.fft.rfft(sig))
    power = mag**2
    total_power = float(np.sum(power) + 1e-12)

    # Dominant frequency
    dom_idx = int(np.argmax(mag[1:]) + 1) if len(mag) > 1 else 0
    dom_freq = float(freqs[dom_idx])

    # Spectral centroid & bandwidth
    spec_centroid = float(np.sum(freqs * power) / total_power)
    spec_bandwidth = float(np.sqrt(max(0.0, np.sum(((freqs - spec_centroid)**2) * power) / total_power)))

    # Band power ratios
    mask_0_2k = freqs < 2000
    mask_2_5k = (freqs >= 2000) & (freqs < 5000)
    mask_5_10k = (freqs >= 5000) & (freqs < 10000)
    mask_10_25k = (freqs >= 10000) & (freqs <= 25000)

    band_0_2k = float(np.sum(power[mask_0_2k]) / total_power)
    band_2_5k = float(np.sum(power[mask_2_5k]) / total_power)
    band_5_10k = float(np.sum(power[mask_5_10k]) / total_power)
    band_10_25k = float(np.sum(power[mask_10_25k]) / total_power)

    return [
        mean_val, std_val, rms_val, min_val, max_val, ptp_val, median_val,
        skew_val, kurt_val, crest_val, shape_val,
        dom_freq, spec_centroid, spec_bandwidth,
        band_0_2k, band_2_5k, band_5_10k, band_10_25k
    ]

def main():
    t0 = time.time()
    print("--- STARTING ACCELERATED PM FEATURE EXTRACTION ---")
    pin_files = sorted(glob.glob(os.path.join(TRAIN_DIR, "data_pin*.csv")))
    if not pin_files:
        raise FileNotFoundError(split_dir)
    individuals = [os.path.basename(f).replace("data_pin", "").replace(".csv", "") for f in pin_files]

    feat_names_template = [
        "mean", "std", "rms", "min", "max", "ptp", "median",
        "skew", "kurt", "crest", "shape",
        "dom_freq", "spec_centroid", "spec_bandwidth",
        "band_0_2k", "band_2_5k", "band_5_10k", "band_10_25k"
    ]

    all_col_names = ["cycle_id", "individual", "cycle_idx", "raw_length", "fault_label", "fault_name"]
    for ch in ["pin", "pdmp", "po"]:
        for fn in feat_names_template:
            all_col_names.append(f"{ch}_{fn}")

    records = []

    for ind in individuals:
        t_ind0 = time.time()
        f_pin = os.path.join(TRAIN_DIR, f"data_pin{ind}.csv")
        f_pdmp = os.path.join(TRAIN_DIR, f"data_pdmp{ind}.csv")
        f_po = os.path.join(TRAIN_DIR, f"data_po{ind}.csv")

        with open(f_pin) as fp1, open(f_pdmp) as fp2, open(f_po) as fp3:
            for idx, (l1, l2, l3) in enumerate(zip(fp1, fp2, fp3, strict=True)):
                p1 = l1.strip().split(",")
                p2 = l2.strip().split(",")
                p3 = l3.strip().split(",")

                lbl = int(p1[0])
                sig_pin = np.array([float(x) for x in p1[1:]], dtype=np.float32)
                sig_pdmp = np.array([float(x) for x in p2[1:]], dtype=np.float32)
                sig_po = np.array([float(x) for x in p3[1:]], dtype=np.float32)

                row = [
                    f"IND{ind}_CYC{idx:05d}",
                    ind,
                    idx,
                    len(sig_pin),
                    lbl,
                    CLASS_MAP[lbl]
                ]

                row.extend(compute_fast_channel_features(sig_pin, "pin"))
                row.extend(compute_fast_channel_features(sig_pdmp, "pdmp"))
                row.extend(compute_fast_channel_features(sig_po, "po"))

                records.append(row)

        print(f"Individual {ind} complete ({idx+1} cycles) in {time.time() - t_ind0:.1f} s")

    print(f"Extraction complete in {time.time() - t0:.1f} s. Building DataFrame...")
    df_features = pd.DataFrame(records, columns=all_col_names)
    print(f"Final shape: {df_features.shape}")

    out_csv = os.path.join(PROCESSED_DIR, "phm_rock_drill_features.csv")
    out_parquet = os.path.join(PROCESSED_DIR, "phm_rock_drill_features.parquet")
    df_features.to_csv(out_csv, index=False)
    df_features.to_parquet(out_parquet, index=False)
    print(f"Saved processed feature dataset:\n  -> {out_csv}\n  -> {out_parquet}")

    feature_cols = [c for c in df_features.columns if c not in ["cycle_id", "individual", "cycle_idx", "raw_length", "fault_label", "fault_name"]]
    stat_summary = df_features[feature_cols].describe().T
    stat_summary.to_csv(os.path.join(OUT_TAB, "feature_statistical_summary.csv"))
    print("Saved feature_statistical_summary.csv")

if __name__ == "__main__":
    main()
