#!/usr/bin/env python3
"""
Vibration Feature Extraction Pipeline for IEEE / PHM Society 2023 Dataset
========================================================================
Extracts physics-informed vibration time-domain, frequency-domain, and
tachometer-assisted order features from 20,480 Hz tri-axial acceleration signals.

Dataset: PHM Society 2023 North America Data Challenge (Gearbox Pitting)
Powertrain: 45 kW AC induction motor drive + single-stage spur gearbox (40/72 teeth)
Channels: Ch1 (ax), Ch2 (ay), Ch3 (az), Ch4 (tachometer pulse)
"""

import os
import re
import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import scipy.stats as stats
from scipy.signal import welch

# Configuration (overridable via environment variables)
DEPLOY_TRAIN_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW_PHM23_DIR = os.environ.get(
    "SMARTMINE_PHM23_RAW_DIR",
    os.path.join(DEPLOY_TRAIN_ROOT, "data", "pm", "phm_2023", "Data_Challenge_PHM2023_training_data"),
)
ZIP_PATH = os.environ.get("SMARTMINE_PHM23_ZIP", "")
OUTPUT_PARQUET = os.environ.get("SMARTMINE_PHM23_PARQUET", os.path.join(DEPLOY_TRAIN_ROOT, "data", "pm", "phm_vibration_features.parquet"))
OUTPUT_CSV = os.environ.get("SMARTMINE_PHM23_CSV", os.path.join(DEPLOY_TRAIN_ROOT, "data", "pm", "phm_vibration_features.csv"))
DATA_DICT_PATH = r"models/model_output/metrics/vibration_2023/vibration_feature_dictionary.csv"
SUMMARY_TABLE_PATH = r"models/model_output/metrics/vibration_2023/dataset_summary.csv"

FS = 20480.0  # Sampling frequency in Hz
DRIVE_TEETH = 40  # Drive gear tooth count
DRIVEN_TEETH = 72  # Driven gear tooth count

def parse_metadata(file_path):
    """Parse operational metadata from folder and filename."""
    parts = file_path.replace("\\", "/").split("/")
    folder = parts[-2]
    fname = parts[-1]

    # Severity level
    sev_match = re.search(r"level_(\d+)", folder)
    severity_level = int(sev_match.group(1)) if sev_match else 0
    is_faulty = 0 if severity_level == 0 else 1

    # Speed (rpm), Load (N), Repetition ID
    # e.g. V1000_100N_1.txt
    op_match = re.search(r"V(\d+)_(\d+)N_(\d+)", fname)
    if op_match:
        speed_rpm = int(op_match.group(1))
        load_N = int(op_match.group(2))
        rep_id = int(op_match.group(3))
    else:
        speed_rpm = 0
        load_N = 0
        rep_id = 0

    op_condition = f"V{speed_rpm}_{load_N}N"

    return {
        "file_name": fname,
        "folder_name": folder,
        "severity_level": severity_level,
        "is_faulty": is_faulty,
        "speed_rpm": speed_rpm,
        "load_N": load_N,
        "op_condition": op_condition,
        "rep_id": rep_id,
    }

def extract_channel_features(sig, prefix="ax"):
    """Extract time-domain and frequency-domain statistics for a single signal."""
    N = len(sig)
    mean_val = float(np.mean(sig))
    std_val = float(np.std(sig))
    rms_val = float(np.sqrt(np.mean(sig**2)))
    peak_val = float(np.max(np.abs(sig)))
    p2p_val = float(np.max(sig) - np.min(sig))
    abs_mean = float(np.mean(np.abs(sig)))
    root_amp = float(np.mean(np.sqrt(np.abs(sig))) ** 2)

    kurt_val = float(stats.kurtosis(sig, fisher=True))
    skew_val = float(stats.skew(sig))

    # Non-dimensional shape factors
    crest_factor = peak_val / (rms_val + 1e-9)
    shape_factor = rms_val / (abs_mean + 1e-9)
    impulse_factor = peak_val / (abs_mean + 1e-9)
    margin_factor = peak_val / (root_amp + 1e-9)

    # Frequency domain via Welch PSD
    nperseg = min(1024, N)
    freqs, psd = welch(sig, fs=FS, nperseg=nperseg)
    total_psd = np.sum(psd) + 1e-12

    spectral_centroid = float(np.sum(freqs * psd) / total_psd)
    spectral_spread = float(np.sqrt(np.sum(((freqs - spectral_centroid) ** 2) * psd) / total_psd))

    # Spectral energy in critical mechanical vibration bands
    low_band_mask = (freqs >= 0) & (freqs <= 500)
    mid_band_mask = (freqs > 500) & (freqs <= 3000)
    high_band_mask = (freqs > 3000) & (freqs <= 10000)

    e_low = float(np.sum(psd[low_band_mask]))
    e_mid = float(np.sum(psd[mid_band_mask]))
    e_high = float(np.sum(psd[high_band_mask]))
    e_ratio_high_low = e_high / (e_low + 1e-9)

    return {
        f"{prefix}_mean": mean_val,
        f"{prefix}_std": std_val,
        f"{prefix}_rms": rms_val,
        f"{prefix}_peak": peak_val,
        f"{prefix}_p2p": p2p_val,
        f"{prefix}_kurtosis": kurt_val,
        f"{prefix}_skewness": skew_val,
        f"{prefix}_crest_factor": crest_factor,
        f"{prefix}_shape_factor": shape_factor,
        f"{prefix}_impulse_factor": impulse_factor,
        f"{prefix}_margin_factor": margin_factor,
        f"{prefix}_spec_centroid": spectral_centroid,
        f"{prefix}_spec_spread": spectral_spread,
        f"{prefix}_energy_low": e_low,
        f"{prefix}_energy_mid": e_mid,
        f"{prefix}_energy_high": e_high,
        f"{prefix}_energy_ratio_hl": e_ratio_high_low,
    }

def process_single_file(file_path):
    """Process a single vibration file from a directory path or zip archive."""
    try:
        meta = parse_metadata(file_path)

        if ZIP_PATH and os.path.exists(ZIP_PATH):
            with zipfile.ZipFile(ZIP_PATH) as zf:
                raw_bytes = zf.read(file_path)
            df = pd.read_csv(io.BytesIO(raw_bytes), sep=r"\s+", header=None, dtype=np.float32)
        else:
            df = pd.read_csv(file_path, sep=r"\s+", header=None, dtype=np.float32)
        arr = df.values
        N = len(arr)
        duration_sec = N / FS
        meta["duration_sec"] = duration_sec
        meta["n_samples"] = N

        # Channels
        ax = arr[:, 0]
        ay = arr[:, 1]
        az = arr[:, 2]
        tach = arr[:, 3]
        amag = np.sqrt(ax**2 + ay**2 + az**2)

        # Extract features for all channels
        feat_ax = extract_channel_features(ax, prefix="ax")
        feat_ay = extract_channel_features(ay, prefix="ay")
        feat_az = extract_channel_features(az, prefix="az")
        feat_amag = extract_channel_features(amag, prefix="amag")

        # Tachometer pulse analysis
        tach_binary = (tach > 0.5).astype(np.int8)
        rising_edges = np.where(np.diff(tach_binary) == 1)[0]
        pulse_count = len(rising_edges)

        if duration_sec > 0:
            est_speed_rpm = (pulse_count / duration_sec) * 60.0
        else:
            est_speed_rpm = 0.0

        gear_mesh_freq = DRIVE_TEETH * (est_speed_rpm / 60.0)

        tach_feats = {
            "tach_pulse_count": pulse_count,
            "tach_est_speed_rpm": est_speed_rpm,
            "gear_mesh_freq": gear_mesh_freq,
        }

        # Combine all features
        record = {**meta, **feat_ax, **feat_ay, **feat_az, **feat_amag, **tach_feats}
        return record
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

def main():
    target = ZIP_PATH if (ZIP_PATH and os.path.exists(ZIP_PATH)) else RAW_PHM23_DIR
    print("=" * 70)
    print("STARTING VIBRATION FEATURE EXTRACTION (THREADED ENGINE)")
    print("Target Input:", target)
    print("Sampling Rate:", FS, "Hz")
    print("=" * 70)

    t_start = time.time()

    if ZIP_PATH and os.path.exists(ZIP_PATH):
        with zipfile.ZipFile(ZIP_PATH) as zf:
            txt_files = [n for n in zf.namelist() if n.endswith(".txt")]
    elif os.path.isdir(RAW_PHM23_DIR):
        txt_files = [
            os.path.join(root, f)
            for root, _, files in os.walk(RAW_PHM23_DIR)
            for f in files
            if f.endswith(".txt")
        ]
    else:
        raise FileNotFoundError(
            f"PHM23 input not found. Set SMARTMINE_PHM23_RAW_DIR or SMARTMINE_PHM23_ZIP (checked {RAW_PHM23_DIR})."
        )

    total_files = len(txt_files)
    print(f"Found {total_files} vibration text files.")

    num_workers = 6
    print(f"Executing extraction using ThreadPoolExecutor with {num_workers} threads...")

    records = []
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(process_single_file, f): f for f in txt_files}

        count = 0
        for future in as_completed(futures):
            res = future.result()
            if res is not None:
                records.append(res)
            count += 1
            if count % 250 == 0 or count == total_files:
                elapsed = time.time() - t_start
                rate = count / elapsed if elapsed > 0 else 0
                pct = count / total_files * 100
                print(f"Progress: {count}/{total_files} files ({pct:.1f}%) | Speed: {rate:.1f} files/s | Elapsed: {elapsed:.1f}s")

    t_end = time.time()
    total_time = t_end - t_start
    print(f"\nExtraction complete in {total_time:.2f} seconds ({total_files/total_time:.1f} files/second)!")

    # Convert to DataFrame
    df_features = pd.DataFrame(records)

    # Sort logically
    df_features = df_features.sort_values(by=["severity_level", "speed_rpm", "load_N", "rep_id"]).reset_index(drop=True)

    print("\nFeature Matrix Shape:", df_features.shape)
    print(f"Total Columns: {df_features.shape[1]}")
    print(f"Total Samples: {df_features.shape[0]}")

    # Save outputs
    os.makedirs(os.path.dirname(OUTPUT_PARQUET), exist_ok=True)
    df_features.to_parquet(OUTPUT_PARQUET, index=False)
    print(f"Saved Parquet: {OUTPUT_PARQUET}")

    df_features.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved CSV: {OUTPUT_CSV}")

    # Generate Summary Table
    summary = df_features.groupby(["severity_level", "folder_name"]).agg(
        file_count=("file_name", "count"),
        speeds_count=("speed_rpm", "nunique"),
        loads_count=("load_N", "nunique"),
        mean_ax_rms=("ax_rms", "mean"),
        mean_ax_kurtosis=("ax_kurtosis", "mean"),
        mean_amag_rms=("amag_rms", "mean")
    ).reset_index()

    os.makedirs(os.path.dirname(SUMMARY_TABLE_PATH), exist_ok=True)
    summary.to_csv(SUMMARY_TABLE_PATH, index=False)
    print(f"Saved Dataset Summary: {SUMMARY_TABLE_PATH}")

    # Generate Data Dictionary
    dict_records = []
    for col in df_features.columns:
        dtype = str(df_features[col].dtype)
        if col in ["file_name", "folder_name", "op_condition"]:
            desc = "Identifier / Operating condition tag"
        elif col in ["severity_level", "is_faulty", "speed_rpm", "load_N", "rep_id", "duration_sec", "n_samples"]:
            desc = "Operational condition parameter or ground-truth severity label"
        elif "tach" in col or "gear_mesh" in col:
            desc = "Tachometer optical pulse and rotational order tracking metric"
        elif "mean" in col or "std" in col or "rms" in col or "peak" in col or "p2p" in col:
            desc = "Time-domain vibration statistical amplitude metric"
        elif "kurtosis" in col or "skewness" in col or "crest" in col or "shape" in col or "impulse" in col or "margin" in col:
            desc = "Time-domain impulse/waveform shape indicator sensitive to pitting impacts"
        elif "spec" in col or "energy" in col:
            desc = "Frequency-domain spectral energy / distribution parameter"
        else:
            desc = "Engineered vibration feature"

        dict_records.append({
            "Feature_Name": col,
            "Data_Type": dtype,
            "Description": desc,
            "Mean": float(df_features[col].mean()) if np.issubdtype(df_features[col].dtype, np.number) else "N/A",
            "Std": float(df_features[col].std()) if np.issubdtype(df_features[col].dtype, np.number) else "N/A"
        })

    df_dict = pd.DataFrame(dict_records)
    df_dict.to_csv(DATA_DICT_PATH, index=False)
    print(f"Saved Data Dictionary: {DATA_DICT_PATH}")
    print("\nFeature extraction completed successfully!")

if __name__ == "__main__":
    main()
