"""
01_validate_pm_data.py
Reproducible validation of the PHM 2022 Rock Drill dataset.
Checks file existence, individual grouping, cycle counts, channel synchronization,
array length distributions, and label consistency without modifying raw files.
"""

import os
import glob
import numpy as np
import pandas as pd

import sys
from pathlib import Path

from src.config import (
        ROCK_DRILL_TRAIN_DIR,
        ROCK_DRILL_VAL_DIR,
        ROCK_DRILL_TEST_DIR,
        ROCK_DRILL_METRICS_DIR
    )
TRAIN_DIR = str(ROCK_DRILL_TRAIN_DIR)
VAL_DIR = str(ROCK_DRILL_VAL_DIR)
TEST_DIR = str(ROCK_DRILL_TEST_DIR)
OUT_TAB = str(ROCK_DRILL_METRICS_DIR)

os.makedirs(OUT_TAB, exist_ok=True)

def validate_split(split_name, split_dir, has_labels=True):
    print(f"\n--- VALIDATING SPLIT: {split_name.upper()} ---")
    pin_files = sorted(glob.glob(os.path.join(split_dir, "data_pin*.csv")))
    if not pin_files:
        raise FileNotFoundError(split_dir)
    individuals = [os.path.basename(f).replace("data_pin", "").replace(".csv", "") for f in pin_files]
    print(f"Found {len(individuals)} individuals in {split_name}: {individuals}")

    total_cycles = 0
    mismatches = 0
    cycle_lengths = []
    labels_recorded = []
    ind_stats = {}

    for ind in individuals:
        f_pin = os.path.join(split_dir, f"data_pin{ind}.csv")
        f_pdmp = os.path.join(split_dir, f"data_pdmp{ind}.csv")
        f_po = os.path.join(split_dir, f"data_po{ind}.csv")

        if not (os.path.exists(f_pin) and os.path.exists(f_pdmp) and os.path.exists(f_po)):
            print(f"ERROR: Missing sensor file for individual {ind}")
            continue

        with open(f_pin) as fp1, open(f_pdmp) as fp2, open(f_po) as fp3:
            ind_cycles = 0
            for line_idx, (l1, l2, l3) in enumerate(zip(fp1, fp2, fp3, strict=True)):
                p1 = l1.strip().split(",")
                p2 = l2.strip().split(",")
                p3 = l3.strip().split(",")

                if has_labels:
                    lbl1, lbl2, lbl3 = int(p1[0]), int(p2[0]), int(p3[0])
                    if not (lbl1 == lbl2 == lbl3):
                        mismatches += 1
                    labels_recorded.append(lbl1)
                    sig1_len = len(p1) - 1
                    sig2_len = len(p2) - 1
                    sig3_len = len(p3) - 1
                else:
                    sig1_len = len(p1)
                    sig2_len = len(p2)
                    sig3_len = len(p3)

                if not (sig1_len == sig2_len == sig3_len):
                    mismatches += 1

                cycle_lengths.append(sig1_len)
                ind_cycles += 1
                total_cycles += 1

            ind_stats[ind] = ind_cycles

    s_len = pd.Series(cycle_lengths)
    print(f"Total verified cycles: {total_cycles}")
    print(f"Cycle length summary (min={s_len.min()}, median={s_len.median()}, max={s_len.max()}, mean={s_len.mean():.2f})")
    print(f"Channel synchronization / label mismatches: {mismatches}")

    res = {
        "split": split_name,
        "individuals": str(individuals),
        "individual_counts": str(ind_stats),
        "total_cycles": total_cycles,
        "mismatches": mismatches,
        "min_len": int(s_len.min()),
        "max_len": int(s_len.max()),
        "mean_len": round(float(s_len.mean()), 2),
        "median_len": float(s_len.median())
    }
    return res, labels_recorded

def main():
    train_res, train_labels = validate_split("training", TRAIN_DIR, has_labels=True)
    val_res, val_labels = validate_split("validation", VAL_DIR, has_labels=True)
    test_res, _ = validate_split("testing", TEST_DIR, has_labels=True)

    df_val = pd.DataFrame([train_res, val_res, test_res])
    out_csv = os.path.join(OUT_TAB, "pm_data_validation_report.csv")
    df_val.to_csv(out_csv, index=False)
    print(f"\nSaved validation report to: {out_csv}")

if __name__ == "__main__":
    main()
