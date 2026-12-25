"""
Unit and Integration Test Suite for OpenMines Resource Optimization Pipeline
=============================================================================
Tests cover:
1. Data ingestion, whitespace handling, and truck-model capacity validation
2. Empirical parameter estimation (payloads, shovel imbalance, elevations)
3. OpenMines configuration generation and schema validation
4. Fleet Capacity SciPy HiGHS LP solver feasibility and constraint bounds
5. OpenMines custom dispatch policies (Dedicated, DSQ, LP Guided)
6. Closed-loop simulation-optimization execution and experiment logging
"""

import os
from pathlib import Path
import pytest
import numpy as np
import pandas as pd

from src.resource_optimization.data_pipeline import HaulageDataLoader, HaulageDataCleaner
from src.resource_optimization.parameter_estimation import EmpiricalParameterEstimator
from src.resource_optimization.simulation_adapter import (
    OpenMinesConfigGenerator,
    OpenMinesSimulatorAdapter,
    DedicatedBaselineDispatcher,
    DynamicShortestQueueDispatcher,
    LPGuidedRateDispatcher,
    CorrectedLPGuidedDispatcher
)
from src.resource_optimization.optimization import FleetCapacityLPOptimizer, SimulationOptimizationEngine


from src.config import RAW_RO_DIR

DATA_DIR = RAW_RO_DIR


@pytest.fixture(scope="module")
def raw_datasets():
    loader = HaulageDataLoader(DATA_DIR)
    df_b = loader.load_dataset_before()
    df_a, df_eq = loader.load_dataset_after()
    return df_b, df_a, df_eq


def test_data_loader_and_schema(raw_datasets):
    """Asserts that raw Excel workbooks load with normalized column names and correct sheet parsing."""
    df_b, df_a, df_eq = raw_datasets

    assert len(df_b) == 52175, f"Expected 52,175 rows in Before, got {len(df_b)}"
    assert len(df_a) == 29898, f"Expected 29,898 rows in After, got {len(df_a)}"
    assert len(df_eq) == 2, f"Expected 2 monthly availability records, got {len(df_eq)}"

    # Check key columns
    assert "EQUIPO" in df_b.columns
    assert "TONELAJE_PLM" in df_b.columns
    assert "truck" in df_a.columns
    assert "tonnage" in df_a.columns
    assert "loadlocelevation" in df_a.columns
    assert "dumplocelevation" in df_a.columns


def test_data_cleaning_and_payload_bounds(raw_datasets):
    """Verifies that integer overflow artifacts (>1000t) and empty payloads are handled."""
    df_b, df_a, _ = raw_datasets
    cleaner = HaulageDataCleaner()

    df_b_clean, audit_b = cleaner.clean_dataset_before(df_b)
    df_a_clean, audit_a = cleaner.clean_dataset_after(df_a)

    # Payloads must be strictly within physical truck limits
    assert df_b_clean["TONELAJE_PLM"].min() >= 100.0
    assert df_b_clean["TONELAJE_PLM"].max() <= 550.0
    assert df_a_clean["tonnage"].min() >= 100.0
    assert df_a_clean["tonnage"].max() <= 550.0

    # Verify exclusions tracked
    assert audit_b["exclusion_breakdown"]["payload_overflow_artifacts"] > 0
    assert audit_b["exclusion_breakdown"]["zero_payload_records"] > 0
    assert audit_a["cleaned_records"] > 25000


def test_parameter_estimation(raw_datasets):
    """Asserts that empirical parameter estimator derives valid payload and elevation statistics."""
    df_b, df_a, df_eq = raw_datasets
    cleaner = HaulageDataCleaner()
    df_b_clean, _ = cleaner.clean_dataset_before(df_b)
    df_a_clean, _ = cleaner.clean_dataset_after(df_a)

    estimator = EmpiricalParameterEstimator(df_b_clean, df_a_clean, df_eq)
    payload_stats = estimator.estimate_truck_payload_parameters()

    # CAT 797F and KOM 930E must have expected tonnage
    assert "CAT 797F" in payload_stats
    assert payload_stats["CAT 797F"]["weighted_mean_tonnes"] >= 370.0
    assert payload_stats["KOM 930E-4SE"]["weighted_mean_tonnes"] >= 300.0

    imbalance = estimator.estimate_shovel_workload_imbalance()
    assert imbalance["dataset_before"]["workload_cv"] > 0.50
    assert imbalance["dataset_after"]["workload_cv"] > 0.50

    elev = estimator.estimate_elevation_and_spatial_profile()
    assert elev["mean_elevation_gain_m"] > 100.0 # Positive uphill climb


def test_openmines_config_generator():
    """Asserts that OpenMines JSON configuration generator produces valid compliant schemas."""
    gen = OpenMinesConfigGenerator("TestMine")
    cfg = gen.build_config(sim_time_minutes=60)

    assert gen.validate_config(cfg) is True
    assert cfg["mine"]["name"] == "TestMine"
    assert len(cfg["load_sites"]) == 3
    assert len(cfg["dump_sites"]) == 3
    assert len(cfg["charging_site"]["trucks"]) == 3


def test_scipy_lp_flow_balancer():
    """Asserts that SciPy HiGHS LP optimizer finds feasible non-negative flow rates and reacts to breakdowns."""
    solver = FleetCapacityLPOptimizer()

    # Normal state (all 3 shovels available)
    res_normal = solver.solve(num_trucks=18, availability_vector=[1.0, 1.0, 1.0])
    assert res_normal["success"] is True
    assert len(res_normal["optimal_trip_rates_per_hr"]) == 3
    assert all(r >= 0.0 for r in res_normal["optimal_trip_rates_per_hr"])
    assert res_normal["truck_hours_consumed"] <= 18.01

    # Breakdown state: Shovel 0 broken (A_0 = 0.0)
    res_broken = solver.solve(num_trucks=18, availability_vector=[0.0, 1.0, 1.0])
    assert res_broken["success"] is True
    assert np.isclose(res_broken["optimal_trip_rates_per_hr"][0], 0.0)
    assert sum(res_broken["optimal_trip_rates_per_hr"][1:]) > 0.0

    # Zero availability and explicit empty equipment list must not fall back to defaults
    res_zero = solver.solve(num_trucks=0, availability_vector=[0.0, 0.0, 0.0])
    assert all(r == 0.0 for r in res_zero["optimal_trip_rates_per_hr"])
    with pytest.raises(ValueError):
        solver.solve(num_trucks=18, shovel_service_rates_per_hr=[])
    with pytest.raises(ValueError):
        FleetCapacityLPOptimizer(shovel_service_rates_per_hr=[]).solve(num_trucks=18)


@pytest.mark.requires_openmines
def test_openmines_simulation_execution():
    """Executes a short OpenMines simulation scenario with DSQ dispatcher and asserts metric extraction."""
    gen = OpenMinesConfigGenerator("OpenMines_Integration_Test")
    # Short 60-minute simulation for fast unit test
    cfg = gen.build_config(
        truck_counts={"CAT 797F": 2, "KOM 930E-4SE": 3},
        sim_time_minutes=60
    )

    adapter = OpenMinesSimulatorAdapter()
    dispatcher = DynamicShortestQueueDispatcher()
    metrics = adapter.run_simulation(dispatcher, cfg)

    assert metrics["status"] == "success"
    assert metrics["dispatcher"] == "DynamicShortestQueueDispatcher"
    assert metrics["sim_duration_min"] == 60
    assert "produced_tons" in metrics
    assert "total_wait_time_min" in metrics


@pytest.mark.requires_openmines
def test_iterative_simulation_optimization_study():
    """Executes closed-loop simulation study across all 3 candidate dispatch policies."""
    gen = OpenMinesConfigGenerator("StudyMine")
    adapter = OpenMinesSimulatorAdapter()
    engine = SimulationOptimizationEngine(gen, adapter, experiment_log_path=Path("outputs/test_experiments.csv"))

    study_res = engine.run_optimization_study(
        truck_counts={"CAT 797F": 2, "KOM 930E-4SE": 3},
        sim_time_minutes=60
    )

    assert len(study_res["all_results"]) == 4
    assert study_res["best_candidate"] is not None
    assert Path("outputs/test_experiments.csv").exists()


@pytest.mark.requires_openmines
def test_reporting_and_figures(raw_datasets, tmp_path):
    """Asserts that publication charts and markdown summary reports are generated successfully."""
    from src.resource_optimization.reporting import (
        plot_policy_benchmarks,
        plot_tradeoff_pareto,
        plot_payload_distributions,
        generate_comparative_summary_markdown
    )

    df_b, df_a, _ = raw_datasets
    cleaner = HaulageDataCleaner()
    df_b_clean, _ = cleaner.clean_dataset_before(df_b)
    df_a_clean, _ = cleaner.clean_dataset_after(df_a)

    exp_history = Path("outputs/test_experiments.csv")
    assert exp_history.exists()

    fig_dir = tmp_path / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Policy benchmarks chart
    p1 = plot_policy_benchmarks(exp_history, fig_dir / "test_policy_benchmarks.png")
    assert p1.exists()
    assert p1.stat().st_size > 1000

    # 2. Tradeoff pareto chart
    p2 = plot_tradeoff_pareto(exp_history, fig_dir / "test_tradeoff.png")
    assert p2.exists()
    assert p2.stat().st_size > 1000

    # 3. Payload distribution chart
    p3 = plot_payload_distributions(df_b_clean, df_a_clean, fig_dir / "test_payloads.png")
    assert p3.exists()
    assert p3.stat().st_size > 1000

    # 4. Summary markdown report
    rep = generate_comparative_summary_markdown(
        exp_history,
        empirical_params={"payload_stats": {"CAT 797F": {"mean": 396.75, "median": 400.0, "std": 2.41, "count": 12892}}},
        output_path=tmp_path / "test_report.md"
    )
    assert rep.exists()
    assert rep.stat().st_size > 500


@pytest.mark.requires_openmines
def test_replicated_simulation_study(tmp_path):
    """Verifies that multi-replication Monte Carlo study computes valid statistical mean and uncertainty bounds."""
    gen = OpenMinesConfigGenerator("ReplicationTestMine")
    adapter = OpenMinesSimulatorAdapter()
    engine = SimulationOptimizationEngine(gen, adapter, experiment_log_path=tmp_path / "rep_history.csv")

    rep_study = engine.run_replicated_study(
        replications=2,
        truck_counts={"CAT 797F": 2, "KOM 930E-4SE": 2},
        sim_time_minutes=30
    )

    assert rep_study["replications"] == 2
    assert len(rep_study["summary_stats"]) == 4
    for stat in rep_study["summary_stats"]:
        assert stat["mean_tons"] >= 0.0
        assert "ci95_tons_low" in stat
        assert "ci95_tons_high" in stat
        assert stat["ci95_tons_low"] <= stat["ci95_tons_high"]


@pytest.mark.requires_openmines
def test_corrected_lp_guided_dispatcher_execution():
    """Asserts that CorrectedLPGuidedDispatcher runs with in-transit lookahead and produces valid metrics."""
    gen = OpenMinesConfigGenerator("CorrectedTestMine")
    cfg = gen.build_config(
        truck_counts={"CAT 797F": 2, "KOM 930E-4SE": 3},
        sim_time_minutes=60
    )

    adapter = OpenMinesSimulatorAdapter()
    dispatcher = CorrectedLPGuidedDispatcher(target_trip_ratios=[0.40, 0.35, 0.25], lp_bias=0.35)
    metrics = adapter.run_simulation(dispatcher, cfg)

    assert metrics["status"] == "success"
    assert metrics["dispatcher"] == "CorrectedLPGuidedDispatcher"
    assert metrics["sim_duration_min"] == 60
    assert metrics["produced_tons"] > 0.0
    assert "total_wait_time_min" in metrics
    assert "avg_queue_delay_per_cycle" in metrics
