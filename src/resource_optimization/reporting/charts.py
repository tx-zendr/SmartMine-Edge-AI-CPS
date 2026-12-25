"""
Visualization and Charting Module for Resource Optimization
============================================================
Generates publication-quality figures comparing empirical mining haulage
characteristics with OpenMines simulation-optimization benchmark outputs.
"""

from pathlib import Path
from typing import Dict, Any, Optional, List
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless execution
import matplotlib.pyplot as plt


def plot_policy_benchmarks(
    experiment_history_path: Path,
    output_path: Path
) -> Path:
    """
    Plots a multi-panel comparative bar chart of the OpenMines dispatching policies:
    1. Total Production Tonnage (tonnes)
    2. Haul Cycles Completed
    3. Average Shovel Queue Delay (minutes/cycle)
    """
    if not experiment_history_path.exists():
        raise FileNotFoundError(f"Experiment history file not found: {experiment_history_path}")

    df = pd.read_csv(experiment_history_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Style settings
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=300)

    policies = df["candidate_name"].tolist()
    labels = [p.replace("_", " ") for p in policies]
    colors = ["#4C72B0", "#DD8452", "#55A868"]

    # 1. Total Produced Tons
    bars1 = axes[0].bar(labels, df["produced_tons"], color=colors, width=0.55, edgecolor="black", linewidth=0.8)
    axes[0].set_title("Total Mine Production (Tonnes)", fontsize=12, fontweight="bold", pad=12)
    axes[0].set_ylabel("Production (Metric Tonnes)", fontsize=10)
    axes[0].tick_params(axis="x", rotation=15)
    for bar in bars1:
        yval = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2.0, yval + (yval * 0.015), f"{yval:,.0f} t", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # 2. Completed Cycles
    bars2 = axes[1].bar(labels, df["completed_cycles"], color=colors, width=0.55, edgecolor="black", linewidth=0.8)
    axes[1].set_title("Completed Haulage Cycles", fontsize=12, fontweight="bold", pad=12)
    axes[1].set_ylabel("Cycle Count", fontsize=10)
    axes[1].tick_params(axis="x", rotation=15)
    for bar in bars2:
        yval = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2.0, yval + 0.5, f"{int(yval)}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # 3. Average Shovel Queue Delay
    bars3 = axes[2].bar(labels, df["avg_queue_delay"], color=colors, width=0.55, edgecolor="black", linewidth=0.8)
    axes[2].set_title("Avg Shovel Queue Delay (Min/Cycle)", fontsize=12, fontweight="bold", pad=12)
    axes[2].set_ylabel("Minutes", fontsize=10)
    axes[2].tick_params(axis="x", rotation=15)
    for bar in bars3:
        yval = bar.get_height()
        axes[2].text(bar.get_x() + bar.get_width() / 2.0, yval + 0.3, f"{yval:.2f} min", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.suptitle("OpenMines 0.2.0 Dispatch Policy Optimization Benchmark", fontsize=14, fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    return output_path


def plot_payload_distributions(
    df_clean_before: pd.DataFrame,
    df_clean_after: pd.DataFrame,
    output_path: Path
) -> Path:
    """
    Plots comparative payload distributions between Before and After empirical datasets,
    highlighting key statistical quantiles and OEM payload targets.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300)

    # Before Dataset
    payload_col_before = "TONELAJE_PLM"
    if payload_col_before in df_clean_before.columns:
        data_before = df_clean_before[payload_col_before].dropna()
        axes[0].hist(data_before, bins=50, color="#1f77b4", alpha=0.75, edgecolor="black", linewidth=0.5)
        axes[0].axvline(data_before.median(), color="red", linestyle="--", linewidth=1.5, label=f"Median: {data_before.median():.1f}t")
        axes[0].axvline(data_before.mean(), color="darkred", linestyle=":", linewidth=1.5, label=f"Mean: {data_before.mean():.1f}t")
        axes[0].set_title(f"Baseline Historical Haulage (Before)\nN = {len(data_before):,} valid cycles", fontsize=11, fontweight="bold")
        axes[0].set_xlabel("Payload (Tonnes)", fontsize=10)
        axes[0].set_ylabel("Frequency", fontsize=10)
        axes[0].legend()

    # After Dataset
    payload_col_after = "TONELAJE" if "TONELAJE" in df_clean_after.columns else "TONELAJE_PLM"
    if payload_col_after in df_clean_after.columns:
        data_after = df_clean_after[payload_col_after].dropna()
        axes[1].hist(data_after, bins=50, color="#2ca02c", alpha=0.75, edgecolor="black", linewidth=0.5)
        axes[1].axvline(data_after.median(), color="red", linestyle="--", linewidth=1.5, label=f"Median: {data_after.median():.1f}t")
        axes[1].axvline(data_after.mean(), color="darkred", linestyle=":", linewidth=1.5, label=f"Mean: {data_after.mean():.1f}t")
        axes[1].set_title(f"Post-Intervention Haulage (After)\nN = {len(data_after):,} valid cycles", fontsize=11, fontweight="bold")
        axes[1].set_xlabel("Payload (Tonnes)", fontsize=10)
        axes[1].set_ylabel("Frequency", fontsize=10)
        axes[1].legend()

    plt.suptitle("Empirical Mine Haulage Payload Distributions (Cleaned Datasets)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    return output_path


def plot_tradeoff_pareto(
    experiment_history_path: Path,
    output_path: Path
) -> Path:
    """
    Plots the Trade-off between Queue Delay vs Production Throughput for all tested policies.
    """
    df = pd.read_csv(experiment_history_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    colors = {"Dedicated_Baseline": "#4C72B0", "Dynamic_Shortest_Queue": "#DD8452", "LP_Guided_Flow_Balancing": "#55A868"}

    for _, row in df.iterrows():
        p_name = row["candidate_name"]
        color = colors.get(p_name, "blue")
        ax.scatter(row["avg_queue_delay"], row["produced_tons"], s=180, color=color, edgecolors="black", linewidth=1.5, zorder=5, label=p_name.replace("_", " "))
        ax.annotate(
            f"{p_name.replace('_', ' ')}\n({row['produced_tons']:,.0f} t, {row['avg_queue_delay']:.2f} min)",
            (row["avg_queue_delay"], row["produced_tons"]),
            textcoords="offset points",
            xytext=(10, 10 if "LP" not in p_name else -25),
            fontsize=9,
            fontweight="bold"
        )

    ax.set_xlabel("Average Shovel Queue Delay (Minutes per Cycle)", fontsize=11)
    ax.set_ylabel("Total Production Throughput (Metric Tonnes)", fontsize=11)
    ax.set_title("Operational Frontier: Throughput vs Shovel Queue Congestion", fontsize=13, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="upper right", frameon=True)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    return output_path
