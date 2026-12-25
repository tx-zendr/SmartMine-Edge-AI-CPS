#!/usr/bin/env python3
"""
Empirical Mine Haulage Data Analysis & Baseline Audit
====================================================
Project: SmartMine Edge AI-CPS — Resource Optimization Module
Repository: SmartMine-Edge-AI-CPS (portable relative paths)

Analyzes empirical haulage datasets (Dataset Before.xlsx & Dataset After.xlsx):
1. Data cleaning and schema validation
2. Outlier filtering and payload statistical analysis
3. Data dictionary creation for both datasets
4. Shovel workload imbalance and shift cycle frequency analysis
5. Baseline KPI extraction (Tonnage, fleet counts, availability, utilization)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# File paths
RAW_DIR = os.environ.get("SMARTMINE_RO_RAW_DIR", r"data/raw/ro")
PROCESSED_DIR = r"data/processed/ro"
OUTPUT_DIR = r"models/model_output/metrics/resource_optimization"
TABLES_DIR = os.path.join(OUTPUT_DIR, "tables")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")

PATH_BEFORE = os.path.join(RAW_DIR, "Dataset Before.xlsx")
PATH_AFTER = os.path.join(RAW_DIR, "Dataset After.xlsx")

def main():
    print("=" * 75)
    print("PHASE 1: EMPIRICAL MINE HAULAGE DATA ANALYSIS & BASELINE AUDIT")
    print("=" * 75)

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(TABLES_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    # -------------------------------------------------------------------------
    # 1. Ingest and Clean Dataset Before.xlsx
    # -------------------------------------------------------------------------
    print("\n[1/5] Ingesting and Cleaning Dataset Before.xlsx...")
    df_raw_b = pd.read_excel(PATH_BEFORE, sheet_name="Datos")
    print(f"  Raw records in Dataset Before: {len(df_raw_b)}")

    # Select clean 14 operational columns
    cols_b = [
        "FECHA", "TURNO", "CREW_OPE", "COD_EXCAV_OPE", "EXCAV_OPERADOR",
        "EQUIPO", "MODELO_CAMION", "MATERIAL", "COMP_ORIGEN", "COMP_DESTINO",
        "COD_PALA", "MODELO_PALA", "MODELO_PALA_TIPO", "TONELAJE_PLM"
    ]
    df_b = df_raw_b[cols_b].copy()

    # Check payload outliers: valid payloads for 240t-400t class trucks
    # Integer overflow artifact (65534) and zero payloads must be flagged
    raw_payload_b = df_b["TONELAJE_PLM"].copy()
    valid_mask_b = (df_b["TONELAJE_PLM"] >= 100.0) & (df_b["TONELAJE_PLM"] <= 550.0)
    anomalies_b = len(df_b) - valid_mask_b.sum()
    print(f"  Payload anomalies filtered (<=100t or >550t or overflow): {anomalies_b} ({anomalies_b/len(df_b)*100:.2f}%)")

    df_b_clean = df_b[valid_mask_b].copy()
    df_b_clean["FECHA"] = pd.to_datetime(df_b_clean["FECHA"])

    # Save cleaned parquet
    out_b_parquet = os.path.join(PROCESSED_DIR, "haulage_before_cleaned.parquet")
    df_b_clean.to_parquet(out_b_parquet, index=False)
    print(f"  Saved cleaned parquet: {out_b_parquet} ({len(df_b_clean)} valid cycles)")

    # -------------------------------------------------------------------------
    # 2. Ingest and Clean Dataset After.xlsx
    # -------------------------------------------------------------------------
    print("\n[2/5] Ingesting and Cleaning Dataset After.xlsx...")
    df_raw_a = pd.read_excel(PATH_AFTER, sheet_name="Datos ", header=1)
    print(f"  Raw records in Dataset After: {len(df_raw_a)}")

    cols_a = [
        "shift", "day", "month", "year", "clientid", "crew", "trktype",
        "shvtype", "truck", "excav", "ShiftHour", "tonnage", "materialname",
        "loadlocationtype", "loadlocation", "loadlocationregion", "loadlocelevation",
        "dumplocation", "dumpunit", "dumpregion", "dumplocelevation", "toper", "eoper"
    ]
    df_a = df_raw_a[cols_a].copy()

    # Check payload validity
    valid_mask_a = (df_a["tonnage"] >= 100.0) & (df_a["tonnage"] <= 550.0)
    anomalies_a = len(df_a) - valid_mask_a.sum()
    print(f"  Payload anomalies filtered in Dataset After: {anomalies_a} ({anomalies_a/len(df_a)*100:.2f}%)")

    df_a_clean = df_a[valid_mask_a].copy()

    # Elevation Delta (climb profile)
    df_a_clean["elevation_gain_m"] = df_a_clean["dumplocelevation"] - df_a_clean["loadlocelevation"]

    out_a_parquet = os.path.join(PROCESSED_DIR, "haulage_after_cleaned.parquet")
    df_a_clean.to_parquet(out_a_parquet, index=False)
    print(f"  Saved cleaned parquet: {out_a_parquet} ({len(df_a_clean)} valid cycles)")

    # Equipment Availability Sheet
    df_equipos = pd.read_excel(PATH_AFTER, sheet_name="Equipos", header=1)
    df_equipos_clean = df_equipos[["Mes", "Total de quipo de medición", "Disponible"]].dropna().copy()
    df_equipos_clean.columns = ["Month", "Total_Fleet", "Available_Fleet"]
    df_equipos_clean["Availability_Pct"] = (df_equipos_clean["Available_Fleet"] / df_equipos_clean["Total_Fleet"]) * 100.0
    print("\n  Official Fleet Availability Records (from Equipos sheet):")
    for _, row in df_equipos_clean.iterrows():
        print(f"    Month: {row['Month']} | Fleet: {int(row['Total_Fleet'])} | Available: {int(row['Available_Fleet'])} | Availability: {row['Availability_Pct']:.2f}%")

    df_equipos_clean.to_csv(os.path.join(TABLES_DIR, "empirical_fleet_availability.csv"), index=False)

    # -------------------------------------------------------------------------
    # 3. Create Comprehensive Data Dictionaries
    # -------------------------------------------------------------------------
    print("\n[3/5] Generating Data Dictionaries...")

    # Dict Before
    dict_b = []
    field_desc_b = {
        "FECHA": ("Operational date of haulage shift", "Date (YYYY-MM-DD)", "Observed"),
        "TURNO": ("Operational shift identifier: D (Day, 12h) / N (Night, 12h)", "Categorical code", "Observed"),
        "CREW_OPE": ("Operator crew roster group (A, B, C, D)", "Categorical code", "Observed"),
        "COD_EXCAV_OPE": ("Excavator operator identification code", "Alphanumeric ID", "Observed"),
        "EXCAV_OPERADOR": ("Full name of excavator operator", "String text", "Observed"),
        "EQUIPO": ("Haul truck equipment identifier (e.g. HT006)", "Alphanumeric ID", "Observed"),
        "MODELO_CAMION": ("Truck model (e.g. CAT 797F, KOM 930E-4SE)", "String model", "Observed"),
        "MATERIAL": ("Mined material type: Mineral (Ore) vs Esteril (Waste)", "Categorical text", "Observed"),
        "COMP_ORIGEN": ("Origin dispatch component / loading bench code", "Alphanumeric zone", "Observed"),
        "COMP_DESTINO": ("Destination component: Chancadora (Crusher) / Botadero (Dump)", "Alphanumeric zone", "Observed"),
        "COD_PALA": ("Loading shovel identifier (e.g. SH003, SH005, LD001)", "Alphanumeric ID", "Observed"),
        "MODELO_PALA": ("Loading shovel model (e.g. PH 4100XPC electric shovel)", "String model", "Observed"),
        "MODELO_PALA_TIPO": ("Shovel drive type: ELECTRICAS (Electric Rope)", "Categorical text", "Observed"),
        "TONELAJE_PLM": ("Payload tonnage measured by truck payload management system", "Metric Tons (t)", "Observed")
    }
    for col in cols_b:
        desc, units, source_type = field_desc_b[col]
        missing_count = int(df_raw_b[col].isna().sum())
        missing_pct = float(missing_count / len(df_raw_b) * 100.0)
        dict_b.append({
            "Field_Name": col,
            "Description": desc,
            "Data_Type": str(df_raw_b[col].dtype),
            "Units": units,
            "Missing_Count": missing_count,
            "Missing_Pct": f"{missing_pct:.2f}%",
            "Provenance": source_type
        })
    pd.DataFrame(dict_b).to_csv(os.path.join(TABLES_DIR, "data_dictionary_before.csv"), index=False)

    # Dict After
    dict_a = []
    field_desc_a = {
        "shift": ("Operational shift: D (Day) / N (Night)", "Categorical code", "Observed"),
        "day": ("Day of month (1-31)", "Integer", "Observed"),
        "month": ("Month of operation (e.g. 5 = May)", "Integer", "Observed"),
        "year": ("Year of operation (24 = 2024)", "Integer", "Observed"),
        "clientid": ("Mine site client identifier", "String text", "Observed"),
        "crew": ("Operator crew roster code (A, B, C, D)", "Categorical code", "Observed"),
        "trktype": ("Haul truck model designation (CAT 797F, etc.)", "String text", "Observed"),
        "shvtype": ("Loading shovel model designation (PH 4100XPC, etc.)", "String text", "Observed"),
        "truck": ("Haul truck equipment ID (e.g. HT080)", "Alphanumeric ID", "Observed"),
        "excav": ("Loading shovel equipment ID (e.g. SH003)", "Alphanumeric ID", "Observed"),
        "ShiftHour": ("Hour of the operational shift (Hour 1 to 12)", "Integer (1-12)", "Observed"),
        "tonnage": ("Payload weight delivered per haul cycle", "Metric Tons (t)", "Observed"),
        "materialname": ("Mined lithology / material description", "String text", "Observed"),
        "loadlocationtype": ("Loading area category (Frente / Bench face)", "String text", "Observed"),
        "loadlocation": ("Specific spatial loading bench code", "String spatial tag", "Observed"),
        "loadlocationregion": ("Pit region designation (e.g. FE5)", "String code", "Observed"),
        "loadlocelevation": ("Elevation above sea level at loading bench", "Meters (m)", "Observed"),
        "dumplocation": ("Dumping destination tag (e.g. BOT-SUR-4120)", "String spatial tag", "Observed"),
        "dumpunit": ("Dumping facility category: Botadero (Waste Dump) / Chancadora (Crusher)", "String category", "Observed"),
        "dumpregion": ("Pit dumping region designation (e.g. FE3)", "String code", "Observed"),
        "dumplocelevation": ("Elevation above sea level at dump destination", "Meters (m)", "Observed"),
        "toper": ("Haul truck operator full name", "String text", "Observed"),
        "eoper": ("Excavator operator full name", "String text", "Observed")
    }
    for col in cols_a:
        desc, units, source_type = field_desc_a[col]
        missing_count = int(df_raw_a[col].isna().sum())
        missing_pct = float(missing_count / len(df_raw_a) * 100.0)
        dict_a.append({
            "Field_Name": col,
            "Description": desc,
            "Data_Type": str(df_raw_a[col].dtype),
            "Units": units,
            "Missing_Count": missing_count,
            "Missing_Pct": f"{missing_pct:.2f}%",
            "Provenance": source_type
        })
    pd.DataFrame(dict_a).to_csv(os.path.join(TABLES_DIR, "data_dictionary_after.csv"), index=False)
    print("  Saved data dictionaries for Before and After datasets.")

    # -------------------------------------------------------------------------
    # 4. Empirical Baseline Metrics & Shovel Workload Imbalance
    # -------------------------------------------------------------------------
    print("\n[4/5] Computing Empirical Baseline Metrics & Shovel Workload Imbalance...")

    # Shift-level aggregation for Dataset Before
    shift_summary_b = df_b_clean.groupby(["FECHA", "TURNO"]).agg(
        total_cycles=("TONELAJE_PLM", "count"),
        total_tonnage=("TONELAJE_PLM", "sum"),
        active_trucks=("EQUIPO", "nunique"),
        active_shovels=("COD_PALA", "nunique"),
        mean_payload=("TONELAJE_PLM", "mean")
    ).reset_index()

    mean_shift_cycles_b = float(shift_summary_b["total_cycles"].mean())
    mean_shift_tonnage_b = float(shift_summary_b["total_tonnage"].mean())
    mean_active_trucks_b = float(shift_summary_b["active_trucks"].mean())
    mean_active_shovels_b = float(shift_summary_b["active_shovels"].mean())

    # Shift-level aggregation for Dataset After (grouped by day, month, shift)
    shift_summary_a = df_a_clean.groupby(["day", "month", "shift"]).agg(
        total_cycles=("tonnage", "count"),
        total_tonnage=("tonnage", "sum"),
        active_trucks=("truck", "nunique"),
        active_shovels=("excav", "nunique"),
        mean_payload=("tonnage", "mean"),
        mean_elev_gain=("elevation_gain_m", "mean")
    ).reset_index()

    mean_shift_cycles_a = float(shift_summary_a["total_cycles"].mean())
    mean_shift_tonnage_a = float(shift_summary_a["total_tonnage"].mean())
    mean_active_trucks_a = float(shift_summary_a["active_trucks"].mean())
    mean_active_shovels_a = float(shift_summary_a["active_shovels"].mean())

    # Shovel Workload Imbalance (Coefficient of Variation of cycles handled across shovels)
    shovel_dist_b = df_b_clean.groupby("COD_PALA").agg(
        cycles=("TONELAJE_PLM", "count"),
        total_tonnage=("TONELAJE_PLM", "sum"),
        mean_payload=("TONELAJE_PLM", "mean")
    ).reset_index()
    shovel_dist_b["pct_total_cycles"] = (shovel_dist_b["cycles"] / shovel_dist_b["cycles"].sum()) * 100.0
    cv_shovel_b = float(shovel_dist_b["cycles"].std() / shovel_dist_b["cycles"].mean())
    shovel_dist_b.to_csv(os.path.join(TABLES_DIR, "shovel_workload_imbalance_before.csv"), index=False)

    shovel_dist_a = df_a_clean.groupby("excav").agg(
        cycles=("tonnage", "count"),
        total_tonnage=("tonnage", "sum"),
        mean_payload=("tonnage", "mean")
    ).reset_index()
    shovel_dist_a["pct_total_cycles"] = (shovel_dist_a["cycles"] / shovel_dist_a["cycles"].sum()) * 100.0
    cv_shovel_a = float(shovel_dist_a["cycles"].std() / shovel_dist_a["cycles"].mean())
    shovel_dist_a.to_csv(os.path.join(TABLES_DIR, "shovel_workload_imbalance_after.csv"), index=False)

    # Baseline Summary Table
    kpi_records = [
        {"KPI_Metric": "Calendar Operational Period", "Dataset_Before": "March 1 - April 2, 2023 (33 days)", "Dataset_After": "May 2024", "Unit": "Period"},
        {"KPI_Metric": "Total Valid Haul Cycles", "Dataset_Before": f"{len(df_b_clean):,}", "Dataset_After": f"{len(df_a_clean):,}", "Unit": "Cycles"},
        {"KPI_Metric": "Average Cycles per 12h Shift", "Dataset_Before": f"{mean_shift_cycles_b:.1f}", "Dataset_After": f"{mean_shift_cycles_a:.1f}", "Unit": "Cycles/Shift"},
        {"KPI_Metric": "Average Tonnage per 12h Shift", "Dataset_Before": f"{mean_shift_tonnage_b:,.1f}", "Dataset_After": f"{mean_shift_tonnage_a:,.1f}", "Unit": "Metric Tons/Shift"},
        {"KPI_Metric": "Mean Payload per Truck Cycle", "Dataset_Before": f"{df_b_clean['TONELAJE_PLM'].mean():.2f}", "Dataset_After": f"{df_a_clean['tonnage'].mean():.2f}", "Unit": "Tons/Cycle"},
        {"KPI_Metric": "Median Payload", "Dataset_Before": f"{df_b_clean['TONELAJE_PLM'].median():.1f}", "Dataset_After": f"{df_a_clean['tonnage'].median():.1f}", "Unit": "Tons/Cycle"},
        {"KPI_Metric": "Active Trucks per Shift", "Dataset_Before": f"{mean_active_trucks_b:.1f}", "Dataset_After": f"{mean_active_trucks_a:.1f}", "Unit": "Trucks"},
        {"KPI_Metric": "Active Shovels per Shift", "Dataset_Before": f"{mean_active_shovels_b:.1f}", "Dataset_After": f"{mean_active_shovels_a:.1f}", "Unit": "Shovels"},
        {"KPI_Metric": "Shovel Workload Imbalance (CV)", "Dataset_Before": f"{cv_shovel_b:.3f}", "Dataset_After": f"{cv_shovel_a:.3f}", "Unit": "Ratio (Std/Mean)"},
        {"KPI_Metric": "Fleet Availability (Equipos Sheet)", "Dataset_Before": "70 - 79% (Industry Range)", "Dataset_After": "87.8% (Mar-24) / 94.4% (May-24)", "Unit": "Percent (%)"},
        {"KPI_Metric": "Mean Net Elevation Gain per Cycle", "Dataset_Before": "N/A (Not recorded)", "Dataset_After": f"{df_a_clean['elevation_gain_m'].mean():.1f}", "Unit": "Meters (m)"}
    ]
    df_kpi_summary = pd.DataFrame(kpi_records)
    df_kpi_summary.to_csv(os.path.join(TABLES_DIR, "empirical_baseline_kpi_summary.csv"), index=False)
    print(f"  Saved baseline KPI summary table: {os.path.join(TABLES_DIR, 'empirical_baseline_kpi_summary.csv')}")

    # -------------------------------------------------------------------------
    # 5. Generate Publication-Quality Figures
    # -------------------------------------------------------------------------
    print("\n[5/5] Generating Empirical Visualizations...")
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

    # Figure 1: Payload Distributions Before vs After
    plt.figure(figsize=(9, 5))
    plt.hist(df_b_clean["TONELAJE_PLM"], bins=40, alpha=0.6, color="#1f77b4", edgecolor="black", label=f"Dataset Before (N={len(df_b_clean):,}, μ={df_b_clean['TONELAJE_PLM'].mean():.1f}t)")
    plt.hist(df_a_clean["tonnage"], bins=40, alpha=0.6, color="#2ca02c", edgecolor="black", label=f"Dataset After (N={len(df_a_clean):,}, μ={df_a_clean['tonnage'].mean():.1f}t)")
    plt.axvline(df_b_clean["TONELAJE_PLM"].mean(), color="#1f77b4", linestyle="--", linewidth=2)
    plt.axvline(df_a_clean["tonnage"].mean(), color="#2ca02c", linestyle="--", linewidth=2)
    plt.title("Empirical Payload Distribution (Mining Haul Truck Fleet)", fontsize=12, fontweight="bold")
    plt.xlabel("Payload (Metric Tons)", fontsize=10)
    plt.ylabel("Cycle Count", fontsize=10)
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "empirical_payload_distribution.png"), dpi=300)
    plt.close()

    # Figure 2: Shovel Workload Imbalance Comparison
    plt.figure(figsize=(10, 5))
    x_shovels = shovel_dist_b.sort_values(by="cycles", ascending=False)
    plt.bar(x_shovels["COD_PALA"], x_shovels["cycles"], color="#d62728", edgecolor="black", alpha=0.8)
    plt.axhline(x_shovels["cycles"].mean(), color="black", linestyle="--", linewidth=1.5, label=f"Mean Cycles per Shovel ({x_shovels['cycles'].mean():.0f})")
    plt.title("Empirical Shovel Workload Imbalance in Baseline Operations (Dataset Before)", fontsize=12, fontweight="bold")
    plt.xlabel("Shovel / Excavator Identifier", fontsize=10)
    plt.ylabel("Total Assigned Haul Cycles", fontsize=10)
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "empirical_shovel_workload_imbalance.png"), dpi=300)
    plt.close()

    # Figure 3: Hourly Haul Cycles within 12h Shift (Dataset After)
    hourly_cycles = df_a_clean.groupby("ShiftHour")["tonnage"].count()
    plt.figure(figsize=(9, 4.5))
    plt.plot(hourly_cycles.index, hourly_cycles.values, marker="o", linewidth=2.5, color="#9467bd")
    plt.title("Empirical Haul Cycles per Shift Hour (12-Hour Operational Shifts)", fontsize=12, fontweight="bold")
    plt.xlabel("Shift Operating Hour (1 to 12)", fontsize=10)
    plt.ylabel("Completed Haul Cycles", fontsize=10)
    plt.xticks(range(1, 13))
    plt.grid(True, alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "empirical_hourly_shift_cycles.png"), dpi=300)
    plt.close()

    # Figure 4: Elevation Gain Profile
    plt.figure(figsize=(8, 4.5))
    plt.hist(df_a_clean["elevation_gain_m"], bins=35, color="#ff7f0e", edgecolor="black", alpha=0.8)
    plt.axvline(df_a_clean["elevation_gain_m"].mean(), color="black", linestyle="--", linewidth=2, label=f"Mean Uphill Climb ({df_a_clean['elevation_gain_m'].mean():.1f} m)")
    plt.title("Empirical Pit Elevation Gain per Loaded Haul Cycle (Dump - Bench)", fontsize=12, fontweight="bold")
    plt.xlabel("Net Elevation Gain (Meters)", fontsize=10)
    plt.ylabel("Haul Cycle Frequency", fontsize=10)
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "empirical_elevation_gain_profile.png"), dpi=300)
    plt.close()

    print("\nPhase 1 Empirical Haulage Analysis successfully completed!")

if __name__ == "__main__":
    main()
