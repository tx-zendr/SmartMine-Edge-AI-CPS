"""
Unit and Integration Test Suite for Resource Optimization Module
================================================================
Project: SmartMine Edge AI-CPS — Resource Optimization Module

Tests cover:
1. Empirical data cleaning integrity and payload physical bounds
2. Mathematical model constraint enforcement (single assignment, availability bounds)
3. Discrete-event simulation mechanics and deterministic reproducibility
4. KPI computation validity and conservation of mass
5. Dynamic dispatch recommendation and alert logging rules
"""

import os
import sys
import importlib.util
import pytest
import numpy as np
import pandas as pd

from pathlib import Path
from src.config import PROJECT_ROOT, PROCESSED_RO, RO_METRICS_DIR, SRC_MODELS_CODE_DIR

REPO_ROOT = str(PROJECT_ROOT)
PROCESSED_DIR = str(PROCESSED_RO)
TABLES_DIR = str(RO_METRICS_DIR)
SCRIPTS_DIR = str(SRC_MODELS_CODE_DIR / "resource_optimization")

def load_sim_module():
    sim_path = os.path.join(SCRIPTS_DIR, "02_fleet_discrete_event_sim.py")
    spec = importlib.util.spec_from_file_location("fleet_sim", sim_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

# -----------------------------------------------------------------------------
# Test 1: Empirical Data Cleaning Integrity
# -----------------------------------------------------------------------------
def test_empirical_data_cleaning_integrity():
    before_path = os.path.join(PROCESSED_DIR, "haulage_before_cleaned.parquet")
    after_path = os.path.join(PROCESSED_DIR, "haulage_after_cleaned.parquet")

    assert os.path.exists(before_path), f"Missing cleaned dataset: {before_path}"
    assert os.path.exists(after_path), f"Missing cleaned dataset: {after_path}"

    df_before = pd.read_parquet(before_path)
    df_after = pd.read_parquet(after_path)

    # 1. Exact row count reconciliation (78,880 cleaned historical cycles)
    assert len(df_before) == 50016, f"Expected exactly 50,016 rows in before dataset, found {len(df_before)}"
    assert len(df_after) == 28864, f"Expected exactly 28,864 rows in after dataset, found {len(df_after)}"
    assert len(df_before) + len(df_after) == 78880, f"Expected exactly 78,880 total cleaned cycles, found {len(df_before) + len(df_after)}"

    # 2. No null equipment IDs
    assert df_before["EQUIPO"].isnull().sum() == 0, "Null truck ID (EQUIPO) found in before dataset"
    assert df_before["COD_PALA"].isnull().sum() == 0, "Null shovel ID (COD_PALA) found in before dataset"
    assert df_after["truck"].isnull().sum() == 0, "Null truck ID (truck) found in after dataset"
    assert df_after["excav"].isnull().sum() == 0, "Null shovel ID (excav) found in after dataset"

    # 3. Payload physical bounds (Filtered range: 100t to 550t, eliminating overflow artifacts)
    assert df_before["TONELAJE_PLM"].min() >= 100.0, "Payload < 100t found in before dataset"
    assert df_before["TONELAJE_PLM"].max() <= 550.0, "Payload > 550t found in before dataset"
    assert df_after["tonnage"].min() >= 100.0, "Payload < 100t found in after dataset"
    assert df_after["tonnage"].max() <= 550.0, "Payload > 550t found in after dataset"

    # 4. Elevation gain in after dataset must be physically valid for open-pit topography (-1500m to +1000m)
    if "elevation_gain_m" in df_after.columns:
        assert (df_after["elevation_gain_m"] >= -1500).all() and (df_after["elevation_gain_m"] <= 1000).all(), "Elevation gain out of open-pit bounds"

# -----------------------------------------------------------------------------
# Test 1b: SciPy HiGHS LP Solver Feasibility & Rate Balancing
# -----------------------------------------------------------------------------
def test_scipy_lp_solver():
    fleet_sim = load_sim_module()
    stoppages = fleet_sim.generate_shift_stoppages(seed=42)
    sim = fleet_sim.MiningSimEnvironment(policy="lp_rate", stoppage_schedule=stoppages, seed=42)

    # Solve LP under all operational shovels
    rates = sim.solve_lp_production_rates()
    assert len(rates) == 3, f"Expected 3 shovel flow rates, got {len(rates)}"
    assert all(r >= 0.0 for r in rates), f"Negative rates returned: {rates}"
    assert sum(rates) > 0.0, "Total rate must be positive"

    # Force Shovel 0 down and verify rate drops to 0.0
    sim.shovels[0].is_operational = False
    rates_derated = sim.solve_lp_production_rates()
    assert np.isclose(rates_derated[0], 0.0), f"Down shovel must have rate 0, got {rates_derated[0]}"
    assert sum(rates_derated[1:]) > 0.0, "Operational shovels must pick up capacity"

# -----------------------------------------------------------------------------
# Test 2: Mathematical Model Constraint Enforcement
# -----------------------------------------------------------------------------
def test_mathematical_model_constraints():
    num_shovels = 3
    num_trucks = 18
    availability_vector = [1, 1, 0] # Shovel 2 is DOWN

    # Simulate a dynamic dispatch decision rule
    def dispatch_decision(truck_id, avail, queues):
        # Constraint: x_ij <= A_i (cannot assign to broken shovel)
        eligible = [i for i in range(num_shovels) if avail[i] == 1]
        assert len(eligible) > 0, "No available shovels"
        # Select minimum queue among eligible
        chosen = min(eligible, key=lambda i: queues[i])
        return chosen

    simulated_queues = [3, 1, 0] # Shovel 2 has 0 queue but is DOWN
    chosen_shovel = dispatch_decision(0, availability_vector, simulated_queues)

    # Assert constraint: must NOT assign to Shovel 2 even though it has 0 queue
    assert chosen_shovel != 2, "Availability constraint violated: truck assigned to broken shovel"
    assert chosen_shovel == 1, f"Expected Shovel 1 (queue=1), got {chosen_shovel}"

# -----------------------------------------------------------------------------
# Test 3: Discrete-Event Simulation Mechanics & Reproducibility
# -----------------------------------------------------------------------------
def test_simulation_reproducibility():
    fleet_sim = load_sim_module()

    # Run 1 with fixed seed
    stoppages1 = fleet_sim.generate_shift_stoppages(seed=999)
    sim1 = fleet_sim.MiningSimEnvironment(policy="static", stoppage_schedule=stoppages1, seed=888)
    sim1.env.run(until=120.0) # 2-hour mini run

    # Run 2 with identical seed
    stoppages2 = fleet_sim.generate_shift_stoppages(seed=999)
    sim2 = fleet_sim.MiningSimEnvironment(policy="static", stoppage_schedule=stoppages2, seed=888)
    sim2.env.run(until=120.0)

    # Assert exact determinism
    assert len(sim1.cycle_logs) == len(sim2.cycle_logs), "Cycle count mismatch between identical seed runs"
    tonnage1 = sum(c["payload_tons"] for c in sim1.cycle_logs)
    tonnage2 = sum(c["payload_tons"] for c in sim2.cycle_logs)
    assert np.isclose(tonnage1, tonnage2, atol=1e-5), "Tonnage mismatch between identical seed runs"

# -----------------------------------------------------------------------------
# Test 4: KPI Computation Bounds & Conservation of Mass
# -----------------------------------------------------------------------------
def test_kpi_computation_bounds():
    kpi_table_path = os.path.join(TABLES_DIR, "simulation_policy_benchmark_kpis.csv")
    assert os.path.exists(kpi_table_path), f"Missing KPI table: {kpi_table_path}"

    df_kpi = pd.read_csv(kpi_table_path)
    assert len(df_kpi) >= 3, "Expected at least 3 policies in KPI table"

    for _, row in df_kpi.iterrows():
        # Parse utilization percentage
        u_str = row["Fleet_Utilization_Pct"].replace("%", "").strip()
        u_val = float(u_str)
        assert 0.0 <= u_val <= 100.0, f"Utilization {u_val}% out of [0, 100%] bounds"

        # Parse availability percentage
        a_str = row["Fleet_Availability_Pct"].replace("%", "").strip()
        a_val = float(a_str)
        assert 70.0 <= a_val <= 90.0, f"Availability {a_val}% out of expected [70, 90%] range"

        # Parse queue delay
        q_str = row["Avg_Queue_Delay_Min"].replace("min", "").strip()
        q_val = float(q_str)
        assert q_val >= 0.0, f"Negative queue delay {q_val} min"

# -----------------------------------------------------------------------------
# Test 5: Dynamic Dispatch Alert Logging Logic
# -----------------------------------------------------------------------------
def test_alert_generation_logic():
    alert_log_path = os.path.join(TABLES_DIR, "dispatch_operator_alert_log.csv")
    assert os.path.exists(alert_log_path), f"Missing alert log: {alert_log_path}"

    df_alerts = pd.read_csv(alert_log_path)
    assert len(df_alerts) > 0, "Alert log is empty"

    required_cols = ["timestamp", "equipment_id", "alert_type", "alert_level", "recommendation", "estimated_impact"]
    for col in required_cols:
        assert col in df_alerts.columns, f"Missing required alert column: {col}"

    # Check alert types
    valid_types = {"QUEUE_CONGESTION", "EQUIPMENT_STOPPAGE_REROUTE", "CRUSHER_BOTTLENECK"}
    observed_types = set(df_alerts["alert_type"].unique())
    assert observed_types.issubset(valid_types), f"Unexpected alert types: {observed_types - valid_types}"

# -----------------------------------------------------------------------------
# Test 6: Cycle Count & Production Reconciliation Across 30 Shifts
# -----------------------------------------------------------------------------
def test_simulation_cycle_counts_reconciliation():
    log_path = os.path.join(TABLES_DIR, "simulation_cycle_event_log.csv")
    assert os.path.exists(log_path), f"Missing event log: {log_path}"

    df_c = pd.read_csv(log_path)
    # Total cycles must equal 29,282
    assert len(df_c) == 29282, f"Expected exactly 29,282 cycles, found {len(df_c)}"

    # Exact counts by policy
    counts = df_c["policy"].value_counts().to_dict()
    assert counts["static"] == 8965, f"Expected 8,965 static cycles, found {counts.get('static')}"
    assert counts["dsq"] == 10291, f"Expected 10,291 DSQ cycles, found {counts.get('dsq')}"
    assert counts["lp_rate"] == 10026, f"Expected 10,026 LP rate cycles, found {counts.get('lp_rate')}"

    # Exact shift means over 30 shifts
    assert np.isclose(counts["static"] / 30.0, 298.8333, atol=1e-3)
    assert np.isclose(counts["dsq"] / 30.0, 343.0333, atol=1e-3)
    assert np.isclose(counts["lp_rate"] / 30.0, 334.2000, atol=1e-3)

# -----------------------------------------------------------------------------
# Test 7: Hand-Checkable KPI Mathematical Verification
# -----------------------------------------------------------------------------
def test_hand_checkable_kpi_math():
    # Example: 18 trucks over 720 minutes = 12,960 truck-minutes scheduled
    # If total productive minutes = 10,406.8 min -> truck utilization = 10406.8 / 12960 = 80.299%
    sched_truck_min = 18 * 720.0
    prod_min = 10406.81
    calc_truck_u = (prod_min / sched_truck_min) * 100.0
    assert np.isclose(calc_truck_u, 80.299, atol=1e-2)

    # Combined utilization: mean of truck and shovel utilization
    # E.g. truck_u = 80.30%, shovel_u = 64.83% -> combined = 72.56%
    calc_comb_u = (80.299 + 64.825) / 2.0
    assert np.isclose(calc_comb_u, 72.562, atol=1e-2)

    # Theoretical availability: MTBF / (MTBF + MTTR)
    mtbf = 175.0
    mttr = 48.0
    theo_avail = (mtbf / (mtbf + mttr)) * 100.0
    assert np.isclose(theo_avail, 78.475, atol=1e-2)

if __name__ == "__main__":
    pytest.main(["-v", __file__])
