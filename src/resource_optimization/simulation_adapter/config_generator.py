"""
OpenMines Configuration Generator and Adapter
==============================================
Generates valid OpenMines JSON configurations conforming strictly to OpenMines 0.2.0 schema:
- Maps truck models (CAT 797F, KOM 930E, KOM 980E) with empirical payload capacities
- Maps shovel benches (P&H 4100XPC rope shovels) with bucket capacities and cycle times
- Maps dump facilities (Waste Dumps & Primary Crusher)
- Configures road distance matrices (l2d, d2l, charging_to_load)
- Validates the generated configuration before passing to OpenMines simulation
"""

import json
from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np


class OpenMinesConfigGenerator:
    """Generates and validates reproducible OpenMines simulation configurations."""

    def __init__(self, mine_name: str = "SmartMine_OpenPit_Fleet"):
        self.mine_name = mine_name

    def build_config(
        self,
        truck_counts: Optional[Dict[str, int]] = None,
        sim_time_minutes: int = 720, # 12-hour shift
        haul_distances_km: Optional[List[float]] = None,
        return_distances_km: Optional[List[float]] = None
    ) -> Dict[str, Any]:
        """
        Builds a compliant OpenMines JSON dictionary.

        Args:
            truck_counts: e.g. {"CAT 797F": 4, "KOM 930E-4SE": 10, "KOM 980E": 4} (18 trucks)
            sim_time_minutes: simulation duration (720 min = 12h)
            haul_distances_km: list of distances from 3 load sites to dumps
        """
        if truck_counts is None:
            # Calibrated 18-truck sub-fleet matching the 3-shovel pit section
            truck_counts = {
                "CAT 797F": 4,
                "KOM 930E-4SE": 10,
                "KOM 980E": 4
            }

        # Empirical capacities (metric tonnes)
        capacities = {
            "CAT 797F": 400,
            "KOM 930E-4SE": 315,
            "KOM 980E": 390
        }

        # Truck speed: loaded uphill ~15 km/h, empty ~25 km/h -> avg ~20 km/h
        speeds = {
            "CAT 797F": 22,
            "KOM 930E-4SE": 24,
            "KOM 980E": 22
        }

        truck_list = []
        for model, count in truck_counts.items():
            if count > 0:
                truck_list.append({
                    "type": model,
                    "count": count,
                    "capacity": capacities.get(model, 330),
                    "speed": speeds.get(model, 25)
                })

        # 3 Load Sites representing Upper, Mid, and Deep Pit benches
        # Primary shovel: P&H 4100XPC with 50-tonne bucket, ~35-second cycle time
        # OpenMines tons is bucket size, cycle_time is minutes per pass
        load_sites = [
            {
                "name": "Load Site 1 (Bench Upper)",
                "position": [0.1, 0.2],
                "shovels": [
                    {
                        "name": "Shovel-01 (P&H 4100XPC)",
                        "tons": 50, # 50t per pass (~7 passes to load 340t)
                        "cycle_time": 0.5, # 30 seconds per bucket swing
                        "position_offset": [0.05, 0.05]
                    }
                ],
                "parkinglot": {
                    "name": "Load Site 1 Parking Lot",
                    "position_offset": [0.05, 0.08]
                }
            },
            {
                "name": "Load Site 2 (Bench Mid-Pit)",
                "position": [0.1, 0.5],
                "shovels": [
                    {
                        "name": "Shovel-02 (P&H 4100XPC)",
                        "tons": 50,
                        "cycle_time": 0.5,
                        "position_offset": [0.05, 0.05]
                    }
                ],
                "parkinglot": {
                    "name": "Load Site 2 Parking Lot",
                    "position_offset": [0.05, 0.08]
                }
            },
            {
                "name": "Load Site 3 (Bench Deep-Pit)",
                "position": [0.1, 0.8],
                "shovels": [
                    {
                        "name": "Shovel-03 (P&H 4100XPC)",
                        "tons": 50,
                        "cycle_time": 0.5,
                        "position_offset": [0.05, 0.05]
                    }
                ],
                "parkinglot": {
                    "name": "Load Site 3 Parking Lot",
                    "position_offset": [0.05, 0.08]
                }
            }
        ]

        # 3 Dump Sites: 2 Waste Dumps and 1 Primary In-Pit Crusher
        dump_sites = [
            {
                "name": "Waste Dump North",
                "position": [0.8, 0.2],
                "dumpers": [
                    {"count": 3, "cycle_time": 2.0, "position_offset": [0.0, 0.05]}
                ],
                "parkinglot": {
                    "name": "Waste Dump North Parking Lot",
                    "position_offset": [0.05, 0.05]
                }
            },
            {
                "name": "Waste Dump South",
                "position": [0.8, 0.5],
                "dumpers": [
                    {"count": 3, "cycle_time": 2.0, "position_offset": [0.0, 0.05]}
                ],
                "parkinglot": {
                    "name": "Waste Dump South Parking Lot",
                    "position_offset": [0.05, 0.05]
                }
            },
            {
                "name": "Primary In-Pit Crusher",
                "position": [0.8, 0.8],
                "dumpers": [
                    {"count": 2, "cycle_time": 2.5, "position_offset": [0.0, 0.05]}
                ],
                "parkinglot": {
                    "name": "Primary Crusher Parking Lot",
                    "position_offset": [0.05, 0.05]
                }
            }
        ]

        # Empirical distance matrices (km)
        # Calibrated from 8-12 min empty travel and 11.5-17 min loaded uphill travel
        # At ~25 km/h, 4-6 km distance matches the 10-15 min travel durations
        l2d_matrix = [
            [4.5, 5.0, 5.5], # From Load Site 1 to Dumps 1, 2, 3
            [5.5, 6.0, 6.2], # From Load Site 2 to Dumps 1, 2, 3
            [6.5, 7.0, 7.2]  # From Load Site 3 to Dumps 1, 2, 3
        ]

        d2l_matrix = [
            [4.0, 5.0, 6.0], # From Dump 1 to Load Sites 1, 2, 3
            [4.5, 5.5, 6.5], # From Dump 2 to Load Sites 1, 2, 3
            [5.0, 6.0, 7.0]  # From Dump 3 to Load Sites 1, 2, 3
        ]

        charging_to_load = [4.0, 5.0, 6.0]

        config = {
            "mine": {
                "name": self.mine_name
            },
            "dispatcher": {
                "type": ["NaiveDispatcher", "FixedGroupDispatcher", "NearestDispatcher"]
            },
            "charging_site": {
                "name": f"{self.mine_name} Central Dispatch Yard",
                "position": [0.0, 0.0],
                "trucks": truck_list
            },
            "load_sites": load_sites,
            "dump_sites": dump_sites,
            "road": {
                "l2d_road_matrix": l2d_matrix,
                "d2l_road_matrix": d2l_matrix,
                "charging_to_load_road_matrix": charging_to_load
            },
            "sim_time": sim_time_minutes
        }

        self.validate_config(config)
        return config

    def validate_config(self, config: Dict[str, Any]) -> bool:
        """Validates that all mandatory OpenMines schema elements are present and structurally sound."""
        assert "mine" in config and "name" in config["mine"], "Missing mine.name"
        assert "charging_site" in config, "Missing charging_site"
        assert len(config["charging_site"].get("trucks", [])) > 0, "No trucks configured"
        assert len(config.get("load_sites", [])) > 0, "No load sites configured"
        assert len(config.get("dump_sites", [])) > 0, "No dump sites configured"
        assert "road" in config, "Missing road block"

        num_loads = len(config["load_sites"])
        num_dumps = len(config["dump_sites"])

        l2d = np.array(config["road"]["l2d_road_matrix"])
        d2l = np.array(config["road"]["d2l_road_matrix"])
        c2l = np.array(config["road"]["charging_to_load_road_matrix"])

        assert l2d.shape == (num_loads, num_dumps), f"l2d shape {l2d.shape} != ({num_loads}, {num_dumps})"
        assert d2l.shape == (num_loads, num_dumps), f"d2l shape {d2l.shape} != ({num_loads}, {num_dumps})"
        assert len(c2l) == num_loads, f"c2l length {len(c2l)} != {num_loads}"

        return True

    def save_config(self, config: Dict[str, Any], output_path: Path) -> Path:
        """Saves configuration to JSON file."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)
        return output_path
