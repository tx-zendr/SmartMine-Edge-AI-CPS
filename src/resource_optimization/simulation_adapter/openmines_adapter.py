"""
OpenMines Execution Adapter and Metrics Extractor
==================================================
Runs OpenMines simulations with chosen dispatchers, handles frame dumping,
and parses structured performance metrics:
- Produced tonnage
- Completed haulage cycles
- Total queue waiting time
- Average service turnaround time
- Match Factor
"""

import os
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

try:
    from openmines.src.cli.run import run_dispatch_sim
    from openmines.src.dispatcher import BaseDispatcher
    OPENMINES_AVAILABLE = True
except ImportError:
    run_dispatch_sim = None
    BaseDispatcher = Any  # type: ignore[assignment,misc]
    OPENMINES_AVAILABLE = False

logger = logging.getLogger(__name__)


class OpenMinesSimulatorAdapter:
    """Provides a safe, reproducible execution interface for OpenMines."""

    def __init__(self, log_dir: Optional[Path] = None):
        if not OPENMINES_AVAILABLE:
            raise ImportError(
                "openmines==0.2.0 is required for OpenMines DES simulation. "
                "Install it in an isolated environment per docs/INSTALLATION_GUIDE.md."
            )
        self.log_dir = Path(log_dir) if log_dir else Path("results")
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def run_simulation(
        self,
        dispatcher: BaseDispatcher,
        config: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Executes an OpenMines simulation scenario with the given dispatcher.

        Returns parsed dictionary containing:
        - produced_tons
        - total_wait_time_min
        - completed_cycles
        - match_factor
        - dispatcher_name
        - status
        """
        logger.info(f"Executing OpenMines simulation using {dispatcher.name}...")

        try:
            # run_dispatch_sim supports config dictionary directly
            ticks = run_dispatch_sim(dispatcher, config)

            summary = ticks.get("summary", {}) if isinstance(ticks, dict) else {}

            # Extract supported metrics
            produced_tons = float(summary["produced_tons"])
            wait_time = float(summary.get("TotalWaitTime", 0.0))
            order_count = int(summary.get("total_order_count", 0))
            match_factor = float(summary.get("MatchingFactor", 0.0))
            haul_orders = summary.get("haul_orders", [])
            completed_cycles = len(haul_orders)

            metrics = {
                "status": "success",
                "dispatcher": dispatcher.name,
                "sim_duration_min": config.get("sim_time", 720),
                "produced_tons": produced_tons,
                "completed_cycles": completed_cycles,
                "total_order_count": order_count,
                "total_wait_time_min": round(wait_time, 2),
                "avg_queue_delay_per_cycle": round(wait_time / max(1, completed_cycles), 2),
                "match_factor": round(match_factor, 3),
                "road_jams_encountered": int(summary.get("RoadJams", 0)),
                "raw_summary": summary
            }

            return metrics

        except Exception as e:
            logger.error(f"OpenMines simulation error: {str(e)}", exc_info=True)
            return {
                "status": "error",
                "dispatcher": dispatcher.name,
                "error_message": str(e)
            }
