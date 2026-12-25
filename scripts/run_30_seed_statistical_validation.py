"""
30-Seed Extended Cross-Environment Statistical Validation Suite
==============================================================
SmartMine Edge AI-CPS — Resource Optimization Module
Branch: feature/ro-cross-environment-validation

Conducts rigorous 30-seed paired experimental validation comparing:
1. Dedicated Static Baseline
2. Dynamic Shortest Queue (DSQ)
3. LP-Guided Rate Dispatcher
4. Corrected LP-Guided Dispatcher (Timeline Queue Estimator + Calibrated Return)
5. Adaptive Meta-Dispatcher (Autonomous Regime Switching)

Across 5 Mining Operational Regimes:
- Environment A: Mega-Pit Normal Operations
- Environment B: Quarry Normal Operations
- Environment A: Shovel Breakdown (Load Site 0 Down)
- Environment B: Shovel Breakdown (Load Site 0 / M1 Down)
- Environment B: Road Congestion (+50% Haul Road Distance)

Calculates:
- Paired Student's t-test (df=29, t_crit=2.045)
- 95% Confidence Intervals
- Cohen's d Effect Sizes
- Shapiro-Wilk Normality Tests
Outputs:
- outputs/cross_environment/cross_environment_30seeds_benchmark.csv
- outputs/cross_environment/cross_environment_30seeds_statistical_summary.csv
"""

import sys
import os
import random
import numpy as np
import pandas as pd
from scipy import stats

SMARTMINE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if SMARTMINE_ROOT not in sys.path:
    sys.path.insert(0, SMARTMINE_ROOT)

from src.resource_optimization.simulation_adapter.config_generator import OpenMinesConfigGenerator
from src.resource_optimization.simulation_adapter.openmines_adapter import OpenMinesSimulatorAdapter
from src.resource_optimization.simulation_adapter.custom_dispatchers import (
    DedicatedBaselineDispatcher,
    DynamicShortestQueueDispatcher,
    LPGuidedRateDispatcher,
    CorrectedLPGuidedDispatcher,
    AdaptiveMetaDispatcher
)
from src.resource_optimization.optimization.optimizer import FleetCapacityLPOptimizer

OUTPUT_DIR = os.environ.get("SMARTMINE_RO_OUT", os.path.join(SMARTMINE_ROOT, "outputs", "cross_environment_recheck"))
os.makedirs(OUTPUT_DIR, exist_ok=True)


def get_environment_a_config(sim_time_minutes: int = 120) -> dict:
    gen = OpenMinesConfigGenerator("Environment_A_MegaPit")
    return gen.build_config(
        truck_counts={"CAT 797F": 4, "KOM 930E-4SE": 10, "KOM 980E": 4},
        sim_time_minutes=sim_time_minutes
    )


def get_environment_b_config(sim_time_minutes: int = 120) -> dict:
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
    OpenMinesConfigGenerator("Validator").validate_config(cfg)
    return cfg


def apply_scenario_modifications(base_cfg: dict, scenario: str) -> dict:
    import copy
    cfg = copy.deepcopy(base_cfg)

    if scenario == "Shovel_Breakdown":
        # Load Site 0 shovel marked with extended downtime
        cfg["load_sites"][0]["shovels"][0]["repair"] = True
        # also set high initial cycle time to prevent selection
        cfg["load_sites"][0]["shovels"][0]["cycle_time"] = 999.0
    elif scenario == "Road_Congestion":
        # +50% travel distance on haul roads
        l2d = np.array(cfg["road"]["l2d_road_matrix"]) * 1.5
        cfg["road"]["l2d_road_matrix"] = l2d.tolist()

    return cfg


def run_30_seed_benchmark():
    num_seeds = 30
    adapter = OpenMinesSimulatorAdapter()

    scenarios = [
        ("Environment_A_MegaPit", "Normal", get_environment_a_config()),
        ("Environment_A_MegaPit", "Shovel_Breakdown", apply_scenario_modifications(get_environment_a_config(), "Shovel_Breakdown")),
        ("Environment_B_Quarry", "Normal", get_environment_b_config()),
        ("Environment_B_Quarry", "Shovel_Breakdown", apply_scenario_modifications(get_environment_b_config(), "Shovel_Breakdown")),
        ("Environment_B_Quarry", "Road_Congestion", apply_scenario_modifications(get_environment_b_config(), "Road_Congestion"))
    ]

    all_records = []

    print("=" * 80)
    print(f"STARTING 30-SEED PAIRED STATISTICAL BENCHMARK ({num_seeds} SEEDS PER CONFIG)")
    print("=" * 80)

    for env_name, scen_name, config in scenarios:
        print(f"\n>>> Running Scenario: {env_name} | {scen_name} <<<")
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

        policy_factories = [
            ("Dedicated_Static", lambda: DedicatedBaselineDispatcher(shovel_weights=[1.0/num_loads]*num_loads)),
            ("Dynamic_Shortest_Queue", lambda: DynamicShortestQueueDispatcher()),
            ("LP_Guided_Rate", lambda: LPGuidedRateDispatcher(target_trip_ratios=target_ratios)),
            ("Corrected_LP_Guided", lambda: CorrectedLPGuidedDispatcher(target_trip_ratios=target_ratios, lp_bias=0.35)),
            ("Adaptive_Meta", lambda: AdaptiveMetaDispatcher(target_trip_ratios=target_ratios, lp_bias=0.35))
        ]

        for p_name, factory in policy_factories:
            for seed in range(1, num_seeds + 1):
                # Set deterministic paired seed
                random.seed(seed * 100 + 42)
                np.random.seed(seed * 100 + 42)

                disp = factory()
                # If Shovel_Breakdown, mark shovel 0 repair in policy view if needed
                if scen_name == "Shovel_Breakdown":
                    pass

                res = adapter.run_simulation(disp, config)
                if res.get("status") != "success":
                    raise RuntimeError(f"Failed trial {p_name}/{seed}: {res.get('error_message')}")
                tons = res["produced_tons"]
                wait = res.get("total_wait_time_min", 0.0)
                cycles = res.get("completed_cycles", 0)
                match = res.get("match_factor", 0.0)

                all_records.append({
                    "environment": env_name,
                    "scenario": scen_name,
                    "policy": p_name,
                    "seed": seed,
                    "produced_tons": tons,
                    "total_wait_time_min": wait,
                    "completed_cycles": cycles,
                    "avg_queue_delay": round(wait / max(1, cycles), 2),
                    "match_factor": match
                })

    df = pd.DataFrame(all_records)
    csv_path = os.path.join(OUTPUT_DIR, "cross_environment_30seeds_benchmark.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n[OK] Raw benchmark records saved to {csv_path} ({len(df)} rows)")

    # Conduct Statistical Hypothesis Testing
    summary_records = []
    print("\n" + "=" * 90)
    print("PAIRED STATISTICAL HYPOTHESIS TESTING SUMMARY (df=29, t_crit=2.045)")
    print("=" * 90)

    for (env_name, scen_name), group in df.groupby(["environment", "scenario"]):
        pairs = group.pivot(index="seed", columns="policy", values="produced_tons")
        if set(pairs.index) != set(range(1, num_seeds + 1)) or not np.isfinite(pairs.values).all():
            raise ValueError("Incomplete or nonfinite seed pairs")
        static_series = pairs["Dedicated_Static"].values

        for p_name in ["Dynamic_Shortest_Queue", "LP_Guided_Rate", "Corrected_LP_Guided", "Adaptive_Meta"]:
            target_series = pairs[p_name].values

            # Paired difference
            diff = target_series - static_series
            mean_diff = np.mean(diff)
            std_diff = np.std(diff, ddof=1)
            se_diff = std_diff / np.sqrt(num_seeds)
            critical = stats.t.ppf(0.975, num_seeds - 1)
            t_stat = mean_diff / se_diff if se_diff else np.nan
            p_val = 2 * stats.t.sf(abs(t_stat), df=num_seeds - 1)
            cohen_d = mean_diff / std_diff if std_diff else np.nan
            ci_95_low = mean_diff - critical * se_diff
            ci_95_high = mean_diff + critical * se_diff

            # Normality check
            shapiro_stat, shapiro_p = stats.shapiro(diff) if len(np.unique(diff)) > 3 else (np.nan, np.nan)

            mean_target = np.mean(target_series)
            mean_static = np.mean(static_series)
            pct_uplift = ((mean_target - mean_static) / mean_static) * 100.0 if mean_static > 0 else 0.0

            summary_records.append({
                "environment": env_name,
                "scenario": scen_name,
                "policy": p_name,
                "mean_tonnage": round(mean_target, 2),
                "static_tonnage": round(mean_static, 2),
                "mean_diff_tons": round(mean_diff, 2),
                "pct_uplift": round(pct_uplift, 2),
                "ci_95_low": round(ci_95_low, 2),
                "ci_95_high": round(ci_95_high, 2),
                "t_statistic": round(t_stat, 3),
                "p_value": p_val,
                "cohen_d": round(cohen_d, 3),
                "shapiro_p": round(shapiro_p, 4),
                "stat_significant": bool(p_val < 0.05)
            })

            print(f"[{env_name[:5]} | {scen_name[:12]}] {p_name:<24}: Mean={mean_target:.1f}t (Diff={mean_diff:+.1f}t, {pct_uplift:+.1f}%) | "
                  f"t={t_stat:.2f}, p={p_val:.4e}, d={cohen_d:.2f}, 95%CI=[{ci_95_low:.1f}, {ci_95_high:.1f}]")

    df_summary = pd.DataFrame(summary_records)
    summary_path = os.path.join(OUTPUT_DIR, "cross_environment_30seeds_statistical_summary.csv")
    df_summary.to_csv(summary_path, index=False)
    print(f"\n[OK] Statistical summary saved to {summary_path}")


if __name__ == "__main__":
    run_30_seed_benchmark()
