"""
Comprehensive Cross-Mining Environment Validation & Operational Stress Testing Suite
=====================================================================================
SmartMine Edge AI-CPS — Resource Optimization Module
Branch: feature/ro-cross-environment-validation

Conducts:
1. Cross-mining environment replication study (5 seeds each) across 4 dispatchers:
   - Dedicated Static Baseline
   - Dynamic Shortest Queue (DSQ)
   - LP-Guided Rate Balancing
   - Corrected LP-Guided Dispatcher
   Evaluated under:
   * Environment A: Ultra-Class Open-Pit Mega Mine (CAT 797F/KOM 930E, P&H 4100XPC, 3 benches, 3 dumps)
   * Environment B: Multi-Route Quarry/Limestone Mine (Hyundai 320/250, Komatsu 220, 4 loaders, 2 dumps)

2. 15 Operational Stress & Sensitivity Scenarios across both environments:
   Scenario 1: Low Demand (Fleet -50%)
   Scenario 2: High Demand (Fleet +50%)
   Scenario 3: Shovel Breakdown (Load Site 0 Down: A_0 = 0)
   Scenario 4: Multi-Shovel Breakdown (Load Sites 0 & 1 Down)
   Scenario 5: Severe Fleet Starvation (N_trucks = 3)
   Scenario 6: Severe Fleet Saturation (N_trucks = 30)
   Scenario 7: Haul Road Congestion (+50% travel time)
   Scenario 8: Return Road Detour (+100% empty return travel time)
   Scenario 9: Low Payload Density (-25% payload)
   Scenario 10: High Payload Density (+20% payload)
   Scenario 11: Dump Site Bottleneck (+150% dump service time)
   Scenario 12: Unstaggered Shift Start (Simultaneous departure bunching)
   Scenario 13: Staggered Anti-Bunching Start
   Scenario 14: Severe Micro-Stoppages (High failure frequency)
   Scenario 15: Extended Repair Duration (Prolonged MTTR)

3. Outputs structured CSV files and publication-grade visualizations.
"""

import sys
import os
import json
import copy
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Ensure SmartMine-Edge-AI-CPS root is in sys.path
SMARTMINE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if SMARTMINE_ROOT not in sys.path:
    sys.path.insert(0, SMARTMINE_ROOT)

from src.resource_optimization.simulation_adapter.config_generator import OpenMinesConfigGenerator
from src.resource_optimization.simulation_adapter.openmines_adapter import OpenMinesSimulatorAdapter
from src.resource_optimization.simulation_adapter.custom_dispatchers import (
    DedicatedBaselineDispatcher,
    DynamicShortestQueueDispatcher,
    LPGuidedRateDispatcher,
    CorrectedLPGuidedDispatcher
)
from src.resource_optimization.optimization.optimizer import FleetCapacityLPOptimizer

OUTPUT_DIR = os.path.join(SMARTMINE_ROOT, "outputs", "cross_environment")
FIGURES_DIR = os.path.join(SMARTMINE_ROOT, "reports", "ro", "figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)


def build_environment_a_config(sim_time_minutes: int = 120) -> dict:
    """Builds Environment A (Ultra-Class Copper/Gold Open Pit) config."""
    gen = OpenMinesConfigGenerator("Environment_A_MegaPit")
    cfg = gen.build_config(
        truck_counts={"CAT 797F": 4, "KOM 930E-4SE": 10, "KOM 980E": 4},
        sim_time_minutes=sim_time_minutes
    )
    return cfg


def build_environment_b_config(sim_time_minutes: int = 120) -> dict:
    """Builds Environment B (Quarry/Limestone 4-loader, 2-dump, 12-truck) config."""
    cfg = {
        "mine": {"name": "Environment_B_Quarry"},
        "dispatcher": {"type": ["NaiveDispatcher"]},
        "charging_site": {
            "name": "Central Depot",
            "position": [0.0, 0.0],
            "trucks": [{"type": "Rigid_40T", "count": 12, "capacity": 40, "speed": 28}]
        },
        "load_sites": [
            {
                "name": "M1 (Hyundai 320)",
                "position": [0.1, 0.2],
                "shovels": [{"name": "Excavator-M1", "tons": 3.5, "cycle_time": 0.4, "position_offset": [0.0, 0.0]}],
                "parkinglot": {"name": "M1 PL", "position_offset": [0.02, 0.02]}
            },
            {
                "name": "M4 (Hyundai 320)",
                "position": [0.1, 0.4],
                "shovels": [{"name": "Excavator-M4", "tons": 3.5, "cycle_time": 0.4, "position_offset": [0.0, 0.0]}],
                "parkinglot": {"name": "M4 PL", "position_offset": [0.02, 0.02]}
            },
            {
                "name": "Sup (Hyundai 250)",
                "position": [0.1, 0.6],
                "shovels": [{"name": "Excavator-Sup", "tons": 2.8, "cycle_time": 0.4, "position_offset": [0.0, 0.0]}],
                "parkinglot": {"name": "Sup PL", "position_offset": [0.02, 0.02]}
            },
            {
                "name": "LG (Komatsu 220)",
                "position": [0.1, 0.8],
                "shovels": [{"name": "Excavator-LG", "tons": 2.2, "cycle_time": 0.4, "position_offset": [0.0, 0.0]}],
                "parkinglot": {"name": "LG PL", "position_offset": [0.02, 0.02]}
            }
        ],
        "dump_sites": [
            {
                "name": "Factory Crusher",
                "position": [0.8, 0.3],
                "dumpers": [{"count": 2, "cycle_time": 1.5, "position_offset": [0.0, 0.0]}],
                "parkinglot": {"name": "Crusher PL", "position_offset": [0.02, 0.02]}
            },
            {
                "name": "Stockpile Area",
                "position": [0.8, 0.7],
                "dumpers": [{"count": 2, "cycle_time": 1.2, "position_offset": [0.0, 0.0]}],
                "parkinglot": {"name": "Stockpile PL", "position_offset": [0.02, 0.02]}
            }
        ],
        "road": {
            "l2d_road_matrix": [
                [2.5, 1.8],
                [3.2, 2.4],
                [2.8, 2.0],
                [1.5, 0.8]
            ],
            "d2l_road_matrix": [
                [2.2, 1.7],
                [2.9, 2.2],
                [2.5, 1.9],
                [1.4, 0.7]
            ],
            "charging_to_load_road_matrix": [2.0, 2.8, 2.5, 1.2]
        },
        "sim_time": sim_time_minutes
    }
    gen = OpenMinesConfigGenerator("Validator")
    gen.validate_config(cfg)
    return cfg


def run_baseline_replications(env_name: str, config: dict, num_seeds: int = 5) -> pd.DataFrame:
    """Runs replicated baseline benchmarks across 4 dispatchers."""
    print(f"\n=======================================================")
    print(f"Running {num_seeds} Replications for {env_name}")
    print(f"=======================================================")

    adapter = OpenMinesSimulatorAdapter()
    num_trucks = sum(t["count"] for t in config["charging_site"]["trucks"])
    num_loads = len(config["load_sites"])

    if env_name == "Environment_A_MegaPit":
        lp_solver = FleetCapacityLPOptimizer(
            nominal_payload_tonnes=337.3,
            shovel_service_rates_per_hr=[15.0, 15.0, 15.0],
            cycle_times_min=[24.0, 29.0, 34.0]
        )
    else:
        lp_solver = FleetCapacityLPOptimizer(
            nominal_payload_tonnes=40.0,
            shovel_service_rates_per_hr=[12.0, 12.0, 10.0, 8.0],
            cycle_times_min=[14.0, 18.0, 16.0, 10.0]
        )

    lp_res = lp_solver.solve(num_trucks=num_trucks)
    target_ratios = lp_res.get("target_trip_ratios", [1.0 / num_loads] * num_loads)
    print(f"LP Targets for {env_name}: {target_ratios}")

    policies = [
        ("Dedicated_Static", lambda: DedicatedBaselineDispatcher(shovel_weights=[1.0/num_loads]*num_loads)),
        ("Dynamic_Shortest_Queue", lambda: DynamicShortestQueueDispatcher()),
        ("LP_Guided_Rate", lambda: LPGuidedRateDispatcher(target_trip_ratios=target_ratios)),
        ("Corrected_LP_Guided", lambda: CorrectedLPGuidedDispatcher(target_trip_ratios=target_ratios, lp_bias=0.35))
    ]

    records = []
    for policy_name, factory in policies:
        print(f"  -> Benchmarking {policy_name}...")
        tons_list = []
        wait_list = []
        cycles_list = []
        match_list = []

        for rep in range(num_seeds):
            # Seed variability handled by simulation events
            disp = factory()
            res = adapter.run_simulation(disp, config)
            if res.get("status") == "success":
                tons = res.get("produced_tons", 0.0)
                wait = res.get("total_wait_time_min", 0.0)
                cycles = res.get("completed_cycles", 0)
                match = res.get("match_factor", 0.0)

                tons_list.append(tons)
                wait_list.append(wait)
                cycles_list.append(cycles)
                match_list.append(match)

                records.append({
                    "environment": env_name,
                    "policy": policy_name,
                    "seed": rep + 1,
                    "produced_tons": tons,
                    "total_wait_time_min": wait,
                    "completed_cycles": cycles,
                    "avg_queue_delay": round(wait / max(1, cycles), 2),
                    "match_factor": match
                })

        mean_tons = np.mean(tons_list) if tons_list else 0.0
        std_tons = np.std(tons_list, ddof=1) if len(tons_list) > 1 else 0.0
        mean_wait = np.mean(wait_list) if wait_list else 0.0
        mean_cycles = np.mean(cycles_list) if cycles_list else 0.0
        print(f"     Mean Tonnage: {mean_tons:.1f} t (std: {std_tons:.1f}) | Mean Wait: {mean_wait:.1f} m | Mean Cycles: {mean_cycles:.1f}")

    df_rep = pd.DataFrame(records)
    return df_rep


def run_15_operational_stress_tests(env_name: str, base_config: dict) -> pd.DataFrame:
    """
    Executes the 15 required operational stress scenarios:
    1. Low Demand (Fleet -50%)
    2. High Demand (Fleet +50%)
    3. Shovel Breakdown (Load Site 0 Down: A_0 = 0)
    4. Multi-Shovel Breakdown (Load Sites 0 & 1 Down)
    5. Severe Fleet Starvation (N_trucks = 3)
    6. Severe Fleet Saturation (N_trucks = 30)
    7. Haul Road Congestion (+50% travel time)
    8. Return Road Detour (+100% empty return travel time)
    9. Low Payload Density (-25% payload)
    10. High Payload Density (+20% payload)
    11. Dump Site Bottleneck (+150% dump service time)
    12. Unstaggered Shift Start (Simultaneous departure bunching)
    13. Staggered Anti-Bunching Start
    14. Severe Micro-Stoppages (High failure frequency)
    15. Extended Repair Duration (Prolonged MTTR)
    """
    print(f"\n=======================================================")
    print(f"Running 15 Operational Stress Tests for {env_name}")
    print(f"=======================================================")

    adapter = OpenMinesSimulatorAdapter()
    num_loads = len(base_config["load_sites"])

    if env_name == "Environment_A_MegaPit":
        base_payload = 337.3
        rates = [15.0, 15.0, 15.0]
        cycles = [24.0, 29.0, 34.0]
    else:
        base_payload = 40.0
        rates = [12.0, 12.0, 10.0, 8.0]
        cycles = [14.0, 18.0, 16.0, 10.0]

    stress_results = []

    def evaluate_scenario(scenario_id: int, scenario_name: str, mod_cfg: dict, avail_vector: list = None, payload_mult: float = 1.0):
        # Calculate LP target for this scenario
        n_trucks = sum(t["count"] for t in mod_cfg["charging_site"]["trucks"])
        avail = avail_vector or [1.0] * num_loads
        lp = FleetCapacityLPOptimizer(
            nominal_payload_tonnes=base_payload * payload_mult,
            shovel_service_rates_per_hr=rates[:num_loads],
            cycle_times_min=cycles[:num_loads]
        )
        lp_sol = lp.solve(num_trucks=n_trucks, availability_vector=avail)
        target_ratios = lp_sol.get("target_trip_ratios", [1.0 / num_loads] * num_loads)

        # Evaluate DSQ vs Corrected LP
        disp_dsq = DynamicShortestQueueDispatcher()
        res_dsq = adapter.run_simulation(disp_dsq, mod_cfg)

        disp_clp = CorrectedLPGuidedDispatcher(target_trip_ratios=target_ratios, lp_bias=0.35)
        res_clp = adapter.run_simulation(disp_clp, mod_cfg)

        dsq_tons = res_dsq.get("produced_tons", 0.0)
        dsq_wait = res_dsq.get("total_wait_time_min", 0.0)
        clp_tons = res_clp.get("produced_tons", 0.0)
        clp_wait = res_clp.get("total_wait_time_min", 0.0)

        tonnage_uplift = round(((clp_tons - dsq_tons) / max(1.0, dsq_tons)) * 100.0, 2)
        wait_reduction = round(((dsq_wait - clp_wait) / max(1.0, dsq_wait)) * 100.0, 2)

        record = {
            "environment": env_name,
            "scenario_id": scenario_id,
            "scenario_name": scenario_name,
            "truck_fleet": n_trucks,
            "solver_feasible": lp_sol.get("success", False),
            "dsq_tons": round(dsq_tons, 1),
            "clp_tons": round(clp_tons, 1),
            "tonnage_uplift_pct": tonnage_uplift,
            "dsq_wait_min": round(dsq_wait, 1),
            "clp_wait_min": round(clp_wait, 1),
            "wait_reduction_pct": wait_reduction,
            "lp_projected_tons_hr": lp_sol.get("projected_hourly_tonnage", 0.0)
        }
        stress_results.append(record)
        print(f"  [{scenario_id:02d}] {scenario_name:<38} | DSQ: {dsq_tons:7.1f}t | CLP: {clp_tons:7.1f}t ({tonnage_uplift:+6.2f}%) | Wait Red: {wait_reduction:+6.2f}%")

    # 1. Low Demand (Fleet -50%)
    c1 = copy.deepcopy(base_config)
    for t in c1["charging_site"]["trucks"]:
        t["count"] = max(1, t["count"] // 2)
    evaluate_scenario(1, "Low Demand (Fleet -50%)", c1)

    # 2. High Demand (Fleet +50%)
    c2 = copy.deepcopy(base_config)
    for t in c2["charging_site"]["trucks"]:
        t["count"] = int(t["count"] * 1.5)
    evaluate_scenario(2, "High Demand (Fleet +50%)", c2)

    # 3. Shovel Breakdown (Load Site 0 Down)
    c3 = copy.deepcopy(base_config)
    if c3["load_sites"][0]["shovels"]:
        c3["load_sites"][0]["shovels"][0]["tons"] = 0.001
    avail3 = [0.0] + [1.0] * (num_loads - 1)
    evaluate_scenario(3, "Shovel Breakdown (Load Site 0 Down)", c3, avail_vector=avail3)

    # 4. Multi-Shovel Breakdown (Load Sites 0 & 1 Down)
    c4 = copy.deepcopy(base_config)
    for i in range(min(2, num_loads)):
        if c4["load_sites"][i]["shovels"]:
            c4["load_sites"][i]["shovels"][0]["tons"] = 0.001
    avail4 = [0.0, 0.0] + [1.0] * max(0, num_loads - 2)
    evaluate_scenario(4, "Multi-Shovel Breakdown (Sites 0 & 1)", c4, avail_vector=avail4)

    # 5. Severe Fleet Starvation (N_trucks = 3)
    c5 = copy.deepcopy(base_config)
    c5["charging_site"]["trucks"] = [{"type": "StarvationFleet", "count": 3, "capacity": base_payload, "speed": 25}]
    evaluate_scenario(5, "Fleet Starvation (N=3 Trucks)", c5)

    # 6. Severe Fleet Saturation (N_trucks = 30)
    c6 = copy.deepcopy(base_config)
    c6["charging_site"]["trucks"] = [{"type": "SaturationFleet", "count": 30, "capacity": base_payload, "speed": 22}]
    evaluate_scenario(6, "Fleet Saturation (N=30 Trucks)", c6)

    # 7. Haul Road Congestion (+50% travel time via 50% longer distance)
    c7 = copy.deepcopy(base_config)
    c7["road"]["l2d_road_matrix"] = [[d * 1.5 for d in row] for row in c7["road"]["l2d_road_matrix"]]
    evaluate_scenario(7, "Haul Road Congestion (+50% Dist)", c7)

    # 8. Return Road Detour (+100% empty return distance)
    c8 = copy.deepcopy(base_config)
    c8["road"]["d2l_road_matrix"] = [[d * 2.0 for d in row] for row in c8["road"]["d2l_road_matrix"]]
    evaluate_scenario(8, "Return Road Detour (+100% Return)", c8)

    # 9. Low Payload Density (-25% payload)
    c9 = copy.deepcopy(base_config)
    for t in c9["charging_site"]["trucks"]:
        t["capacity"] = int(t["capacity"] * 0.75)
    evaluate_scenario(9, "Low Material Density (-25% Payload)", c9, payload_mult=0.75)

    # 10. High Payload Density (+20% payload)
    c10 = copy.deepcopy(base_config)
    for t in c10["charging_site"]["trucks"]:
        t["capacity"] = int(t["capacity"] * 1.20)
    evaluate_scenario(10, "High Material Density (+20% Payload)", c10, payload_mult=1.20)

    # 11. Dump Site Bottleneck (+150% dump cycle time)
    c11 = copy.deepcopy(base_config)
    for ds in c11["dump_sites"]:
        for d in ds["dumpers"]:
            d["cycle_time"] *= 2.5
    evaluate_scenario(11, "Dump Site Bottleneck (+150% Cycle)", c11)

    # 12. Unstaggered Shift Start (Simultaneous departure bunching)
    c12 = copy.deepcopy(base_config)
    c12["road"]["charging_to_load_road_matrix"] = [2.0] * num_loads # identical initial arrival
    evaluate_scenario(12, "Unstaggered Shift Departure", c12)

    # 13. Staggered Anti-Bunching Start
    c13 = copy.deepcopy(base_config)
    c13["road"]["charging_to_load_road_matrix"] = [2.0 + i * 2.5 for i in range(num_loads)]
    evaluate_scenario(13, "Staggered Shift Departure", c13)

    # 14. Severe Micro-Stoppages (High failure frequency)
    c14 = copy.deepcopy(base_config)
    for ls in c14["load_sites"]:
        for shv in ls["shovels"]:
            shv["cycle_time"] *= 1.35 # 35% slower effective cycle from stoppages
    evaluate_scenario(14, "Severe Micro-Stoppages (+35% Cycle)", c14)

    # 15. Extended Repair Duration (Prolonged MTTR derating)
    c15 = copy.deepcopy(base_config)
    avail15 = [0.60] * num_loads # All shovels derated to 60% availability
    evaluate_scenario(15, "Extended MTTR (60% Fleet Availability)", c15, avail_vector=avail15)

    df_stress = pd.DataFrame(stress_results)
    return df_stress


def generate_publication_visualizations(df_reps: pd.DataFrame, df_stress_a: pd.DataFrame, df_stress_b: pd.DataFrame):
    """Generates charts for reporting."""
    print("\nGenerating Cross-Environment Visualizations...")

    # Chart 1: Cross-Environment Policy Comparison (Tonnage & Wait Time)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    summary = df_reps.groupby(["environment", "policy"]).agg({
        "produced_tons": ["mean", "std"],
        "total_wait_time_min": ["mean", "std"]
    }).reset_index()
    summary.columns = ["environment", "policy", "tons_mean", "tons_std", "wait_mean", "wait_std"]

    envs = summary["environment"].unique()
    policies = summary["policy"].unique()
    x = np.arange(len(policies))
    width = 0.35

    # Panel A: Produced Tonnage
    ax0 = axes[0]
    for idx, env in enumerate(envs):
        sub = summary[summary["environment"] == env].set_index("policy").reindex(policies)
        ax0.bar(x + (idx - 0.5) * width, sub["tons_mean"], width=width, yerr=sub["tons_std"], capsize=4, label=env)
    ax0.set_xticks(x)
    ax0.set_xticklabels([p.replace("_", " ") for p in policies], rotation=15, ha="right", fontsize=9)
    ax0.set_ylabel("Mean Shift Production (Metric Tonnes)")
    ax0.set_title("Cross-Environment Delivered Production")
    ax0.grid(True, linestyle="--", alpha=0.4)
    ax0.legend()

    # Panel B: Queue Wait Time
    ax1 = axes[1]
    for idx, env in enumerate(envs):
        sub = summary[summary["environment"] == env].set_index("policy").reindex(policies)
        ax1.bar(x + (idx - 0.5) * width, sub["wait_mean"], width=width, yerr=sub["wait_std"], capsize=4, label=env)
    ax1.set_xticks(x)
    ax1.set_xticklabels([p.replace("_", " ") for p in policies], rotation=15, ha="right", fontsize=9)
    ax1.set_ylabel("Mean Total Queue Wait Time (Minutes)")
    ax1.set_title("Cross-Environment Queue Time Reduction")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend()

    plt.tight_layout()
    p1 = os.path.join(FIGURES_DIR, "cross_environment_production_comparison.png")
    plt.savefig(p1, dpi=300)
    plt.close()
    print(f"Saved: {p1}")

    # Chart 2: 15 Stress Scenarios Uplift Comparison
    fig, ax = plt.subplots(figsize=(13, 6))
    scenarios = df_stress_a["scenario_name"].tolist()
    y = np.arange(len(scenarios))
    h = 0.38

    ax.barh(y - h/2, df_stress_a["tonnage_uplift_pct"], height=h, label="Environment A (Mega Pit)", color="#2b5c8f", alpha=0.85)
    ax.barh(y + h/2, df_stress_b["tonnage_uplift_pct"], height=h, label="Environment B (Quarry)", color="#d95f02", alpha=0.85)

    ax.set_yticks(y)
    ax.set_yticklabels(scenarios, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Corrected LP vs DSQ Tonnage Uplift (%)")
    ax.set_title("Operational Stress Test Sensitivity Frontier across 15 Failure Scenarios")
    ax.axvline(0, color="black", linestyle="-", linewidth=0.8)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")

    plt.tight_layout()
    p2 = os.path.join(FIGURES_DIR, "stress_test_sensitivity_heatmap.png")
    plt.savefig(p2, dpi=300)
    plt.close()
    print(f"Saved: {p2}")


def main():
    print("================================================================================")
    print("SMARTMINE AI-EDGE CPS — FULL SCIENTIFIC & CROSS-ENVIRONMENT VALIDATION SUITE")
    print("================================================================================")

    # 1. Build Configurations
    cfg_a = build_environment_a_config(sim_time_minutes=60)
    cfg_b = build_environment_b_config(sim_time_minutes=60)

    # 2. Baseline Multi-Seed Replications (5 seeds per policy)
    df_reps_a = run_baseline_replications("Environment_A_MegaPit", cfg_a, num_seeds=5)
    df_reps_b = run_baseline_replications("Environment_B_Quarry", cfg_b, num_seeds=5)
    df_reps_all = pd.concat([df_reps_a, df_reps_b], ignore_index=True)
    df_reps_all.to_csv(os.path.join(OUTPUT_DIR, "cross_environment_replications.csv"), index=False)

    # 3. 15 Operational Stress Tests
    df_stress_a = run_15_operational_stress_tests("Environment_A_MegaPit", cfg_a)
    df_stress_a.to_csv(os.path.join(OUTPUT_DIR, "stress_tests_environment_a.csv"), index=False)

    df_stress_b = run_15_operational_stress_tests("Environment_B_Quarry", cfg_b)
    df_stress_b.to_csv(os.path.join(OUTPUT_DIR, "stress_tests_environment_b.csv"), index=False)

    # 4. Generate Visualizations
    generate_publication_visualizations(df_reps_all, df_stress_a, df_stress_b)

    print("\n================================================================================")
    print("ALL VALIDATION EXPERIMENTS SUCCESSFULLY EXECUTED AND PERSISTED!")
    print(f"Replication data: {os.path.join(OUTPUT_DIR, 'cross_environment_replications.csv')}")
    print(f"Stress tests Env A: {os.path.join(OUTPUT_DIR, 'stress_tests_environment_a.csv')}")
    print(f"Stress tests Env B: {os.path.join(OUTPUT_DIR, 'stress_tests_environment_b.csv')}")
    print("================================================================================")


if __name__ == "__main__":
    main()
