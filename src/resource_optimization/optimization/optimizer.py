"""
Optimization Engine & Iterative Simulation-Optimization Loop
=============================================================
Formulates mathematical fleet allocation & LP flow rate balancing:
- Upper-level Linear Program solved via SciPy HiGHS:
    max sum(C * r_i)
    s.t. sum((T_i/60) * r_i) <= N_trucks
         0 <= r_i <= mu_i * A_i
- Closed-loop iterative candidate proposal and simulation evaluation
- Tracks experiment history in persistent structured storage
"""

import time
import json
import hashlib
from typing import Dict, Any, List, Tuple, Optional
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linprog

from ..simulation_adapter.config_generator import OpenMinesConfigGenerator
from ..simulation_adapter.openmines_adapter import OpenMinesSimulatorAdapter
from ..simulation_adapter.custom_dispatchers import (
    DedicatedBaselineDispatcher,
    DynamicShortestQueueDispatcher,
    LPGuidedRateDispatcher,
    CorrectedLPGuidedDispatcher
)


class FleetCapacityLPOptimizer:
    """
    Mathematical solver for optimal shovel trip flow rates.
    Solves linear programming model using SciPy HiGHS.
    """

    def __init__(
        self,
        nominal_payload_tonnes: float = 337.3,
        shovel_service_rates_per_hr: Optional[List[float]] = None,
        cycle_times_min: Optional[List[float]] = None
    ):
        self.payload = nominal_payload_tonnes
        # Default for 3 benches (Upper, Mid, Deep)
        self.max_service_rates = [15.0, 15.0, 15.0] if shovel_service_rates_per_hr is None else shovel_service_rates_per_hr
        self.cycle_times = [24.0, 29.0, 34.0] if cycle_times_min is None else cycle_times_min

    def solve(
        self,
        num_trucks: int = 18,
        availability_vector: Optional[List[float]] = None,
        shovel_service_rates_per_hr: Optional[List[float]] = None,
        cycle_times_min: Optional[List[float]] = None,
        nominal_payload_tonnes: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Solves:
            max sum(payload * r_i)
            s.t. sum(cycle_time_hr * r_i) <= num_trucks
                 0 <= r_i <= max_rate_i * A_i
        """
        service_rates = self.max_service_rates if shovel_service_rates_per_hr is None else shovel_service_rates_per_hr
        cycle_times = self.cycle_times if cycle_times_min is None else cycle_times_min
        payload = self.payload if nominal_payload_tonnes is None else nominal_payload_tonnes
        n_shovels = len(service_rates)
        avail = [1.0] * n_shovels if availability_vector is None else availability_vector
        if (not n_shovels or len(avail) != n_shovels or len(cycle_times) != n_shovels
                or not np.isfinite([num_trucks, payload, *avail, *cycle_times, *service_rates]).all()
                or num_trucks < 0 or payload <= 0 or min(cycle_times) <= 0
                or min(service_rates) < 0 or not all(0 <= x <= 1 for x in avail)):
            raise ValueError("Invalid capacity, dimensions or availability")

        # Objective: maximize throughput -> minimize negative payload
        c = [-payload] * n_shovels

        # Constraint: sum((T_i/60) * r_i) <= num_trucks
        A_ub = [[cycle_times[i] / 60.0 for i in range(n_shovels)]]
        b_ub = [float(num_trucks)]

        bounds = []
        for i in range(n_shovels):
            upper = service_rates[i] * avail[i]
            bounds.append((0.0, max(0.0, upper)))


        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")

        if res.success:
            optimal_rates = [float(x) for x in res.x]
            total_tons_hr = sum(optimal_rates) * payload
            total_trucks_used = sum((cycle_times[i] / 60.0) * optimal_rates[i] for i in range(n_shovels))
            rate_sum = sum(optimal_rates) or 1.0
            trip_ratios = [r / rate_sum for r in optimal_rates]

            return {
                "success": True,
                "optimal_trip_rates_per_hr": optimal_rates,
                "target_trip_ratios": trip_ratios,
                "projected_hourly_tonnage": round(total_tons_hr, 1),
                "truck_hours_consumed": round(total_trucks_used, 2),
                "solver_message": res.message
            }
        else:
            return {
                "success": False,
                "optimal_trip_rates_per_hr": [0.0] * n_shovels,
                "target_trip_ratios": [1.0 / n_shovels] * n_shovels,
                "error": res.message
            }


class SimulationOptimizationEngine:
    """
    Iterative simulation-optimization coordinator.
    Evaluates candidate policies, logs experiments, and returns best solution.
    """

    def __init__(
        self,
        config_gen: OpenMinesConfigGenerator,
        sim_adapter: OpenMinesSimulatorAdapter,
        experiment_log_path: Optional[Path] = None
    ):
        self.config_gen = config_gen
        self.sim_adapter = sim_adapter
        self.log_path = experiment_log_path or Path("outputs/optimization_runs/experiment_history.csv")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.history: List[Dict[str, Any]] = []

    def evaluate_candidate(
        self,
        candidate_name: str,
        dispatcher,
        config: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Runs candidate evaluation through OpenMines simulation."""
        start_time = time.time()
        res = self.sim_adapter.run_simulation(dispatcher, config)
        elapsed = time.time() - start_time

        config_hash = hashlib.md5(json.dumps(config, sort_keys=True).encode()).hexdigest()[:8]

        record = {
            "experiment_id": f"EXP_{len(self.history)+1:03d}_{candidate_name}",
            "candidate_name": candidate_name,
            "dispatcher_type": dispatcher.__class__.__name__,
            "config_hash": config_hash,
            "sim_duration_min": config.get("sim_time", 720),
            "produced_tons": res.get("produced_tons", 0.0),
            "completed_cycles": res.get("completed_cycles", 0),
            "total_wait_time_min": res.get("total_wait_time_min", 0.0),
            "avg_queue_delay": res.get("avg_queue_delay_per_cycle", 0.0),
            "match_factor": res.get("match_factor", 0.0),
            "execution_runtime_sec": round(elapsed, 2),
            "status": res.get("status", "unknown")
        }

        self.history.append(record)
        self._persist_history()
        return record

    def run_optimization_study(
        self,
        truck_counts: Optional[Dict[str, int]] = None,
        sim_time_minutes: int = 720
    ) -> Dict[str, Any]:
        """
        Runs complete benchmark evaluation:
        1. Dedicated Baseline (Static dedicated assignment)
        2. Dynamic Shortest Queue (DSQ)
        3. LP-Guided Flow Balancing (Two-Stage Optimal)
        """
        config = self.config_gen.build_config(
            truck_counts=truck_counts,
            sim_time_minutes=sim_time_minutes
        )

        lp_solver = FleetCapacityLPOptimizer()
        total_trucks = sum((truck_counts or {"default": 18}).values())
        lp_res = lp_solver.solve(num_trucks=total_trucks)

        candidates = [
            ("Dedicated_Baseline", DedicatedBaselineDispatcher()),
            ("Dynamic_Shortest_Queue", DynamicShortestQueueDispatcher()),
            ("LP_Guided_Flow_Balancing", LPGuidedRateDispatcher(target_trip_ratios=lp_res.get("target_trip_ratios"))),
            ("Corrected_LP_Guided", CorrectedLPGuidedDispatcher(target_trip_ratios=lp_res.get("target_trip_ratios")))
        ]

        results = []
        for name, disp in candidates:
            rec = self.evaluate_candidate(name, disp, config)
            results.append(rec)

        df_res = pd.DataFrame(results)
        # Select best candidate based on highest throughput and lowest queue delay
        best_candidate = df_res.sort_values(by=["produced_tons", "total_wait_time_min"], ascending=[False, True]).iloc[0].to_dict()

        return {
            "all_results": results,
            "best_candidate": best_candidate,
            "lp_projection": lp_res
        }

    def run_replicated_study(
        self,
        replications: int = 3,
        truck_counts: Optional[Dict[str, int]] = None,
        sim_time_minutes: int = 180
    ) -> Dict[str, Any]:
        """
        Executes multi-replication Monte Carlo simulation study to quantify statistical
        uncertainty (mean, std, 95% confidence intervals) across dispatch policies.
        """
        config = self.config_gen.build_config(
            truck_counts=truck_counts,
            sim_time_minutes=sim_time_minutes
        )

        lp_solver = FleetCapacityLPOptimizer()
        total_trucks = sum((truck_counts or {"default": 18}).values())
        lp_res = lp_solver.solve(num_trucks=total_trucks)

        candidate_factories = [
            ("Dedicated_Baseline", lambda: DedicatedBaselineDispatcher()),
            ("Dynamic_Shortest_Queue", lambda: DynamicShortestQueueDispatcher()),
            ("LP_Guided_Flow_Balancing", lambda: LPGuidedRateDispatcher(target_trip_ratios=lp_res.get("target_trip_ratios"))),
            ("Corrected_LP_Guided", lambda: CorrectedLPGuidedDispatcher(target_trip_ratios=lp_res.get("target_trip_ratios")))
        ]

        summary_stats = []

        for name, factory in candidate_factories:
            rep_results = []
            for rep in range(replications):
                disp = factory()
                rec = self.evaluate_candidate(f"{name}_rep{rep+1}", disp, config)
                rep_results.append(rec)

            df_rep = pd.DataFrame(rep_results)
            mean_tons = float(df_rep["produced_tons"].mean())
            std_tons = float(df_rep["produced_tons"].std(ddof=1)) if replications > 1 else 0.0
            mean_delay = float(df_rep["avg_queue_delay"].mean())
            std_delay = float(df_rep["avg_queue_delay"].std(ddof=1)) if replications > 1 else 0.0
            mean_cycles = float(df_rep["completed_cycles"].mean())

            summary_stats.append({
                "candidate_name": name,
                "replications": replications,
                "mean_tons": round(mean_tons, 2),
                "std_tons": round(std_tons, 2),
                "ci95_tons_low": round(mean_tons - 1.96 * (std_tons / np.sqrt(replications)), 2) if replications > 1 else mean_tons,
                "ci95_tons_high": round(mean_tons + 1.96 * (std_tons / np.sqrt(replications)), 2) if replications > 1 else mean_tons,
                "mean_cycles": round(mean_cycles, 1),
                "mean_avg_queue_delay": round(mean_delay, 2),
                "std_avg_queue_delay": round(std_delay, 2)
            })

        return {
            "replications": replications,
            "summary_stats": summary_stats,
            "lp_projection": lp_res
        }

    def _persist_history(self):
        """Saves experiment history to persistent CSV storage."""
        df = pd.DataFrame(self.history)
        df.to_csv(self.log_path, index=False)
