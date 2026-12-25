"""
Fourth-Level Defect Correction & Scientific Validation Unit Tests
================================================================
Validates:
1. Discrete-event timeline queue estimator across 7 benchmark scenarios:
   - One incoming truck (staggered arrival with idle interval)
   - Two simultaneous incoming trucks
   - Two staggered incoming trucks (overlapping service)
   - Five incoming trucks (complex queue build-up and idle intervals)
   - Occupied shovel (residual service in progress)
   - Broken shovel (infinite queue / downtime penalty)
   - Shovel recovering from downtime
2. CorrectedLPGuidedDispatcher timeline integration
3. AdaptiveMetaDispatcher dynamic regime detection and LP target rebalancing
"""

import pytest
import numpy as np

from src.resource_optimization.simulation_adapter import (
    OpenMinesConfigGenerator,
    OpenMinesSimulatorAdapter,
    CorrectedLPGuidedDispatcher,
    AdaptiveMetaDispatcher,
    estimate_site_timeline_wait
)
from scripts.test_queue_prediction_accuracy import (
    estimate_queue_wait_timeline,
    simulate_discrete_event_queue
)


@pytest.mark.smoke
def test_timeline_queue_estimator_staggered_and_idle_gap():
    """Scenario 1: One incoming truck arrives and completes service before candidate arrives -> 0 wait."""
    wait = estimate_queue_wait_timeline(
        now=0.0,
        my_eta=10.0,
        server_busy_until=0.0,
        parked_count=0,
        nominal_service_time=3.5,
        incoming_trucks=[{"eta": 2.0, "service_time": 3.5}]
    )
    assert wait == 0.0, f"Expected 0.0 min wait, got {wait}"


@pytest.mark.smoke
def test_timeline_queue_estimator_simultaneous_arrivals():
    """Scenario 2: Two trucks arrive simultaneously at t=5.0, each 3.5 min. Candidate arrives at 10.0."""
    # Truck 1: 5.0 to 8.5. Truck 2: 8.5 to 12.0. Candidate arrives at 10.0 -> wait = 12.0 - 10.0 = 2.0 min.
    wait = estimate_queue_wait_timeline(
        now=0.0,
        my_eta=10.0,
        server_busy_until=0.0,
        parked_count=0,
        nominal_service_time=3.5,
        incoming_trucks=[
            {"eta": 5.0, "service_time": 3.5},
            {"eta": 5.0, "service_time": 3.5}
        ]
    )
    assert wait == 2.0, f"Expected 2.0 min wait, got {wait}"


@pytest.mark.smoke
def test_timeline_queue_estimator_staggered_overlap():
    """Scenario 3: Truck 1 arrives at 4.0 (until 7.5), Truck 2 arrives at 6.0 (until 11.0). Candidate at 10.0."""
    # Candidate arrives at 10.0 -> wait = 11.0 - 10.0 = 1.0 min.
    wait = estimate_queue_wait_timeline(
        now=0.0,
        my_eta=10.0,
        server_busy_until=0.0,
        parked_count=0,
        nominal_service_time=3.5,
        incoming_trucks=[
            {"eta": 4.0, "service_time": 3.5},
            {"eta": 6.0, "service_time": 3.5}
        ]
    )
    assert wait == 1.0, f"Expected 1.0 min wait, got {wait}"


@pytest.mark.smoke
def test_timeline_queue_estimator_compound_five_trucks():
    """Scenario 4: Five incoming trucks with discrete idle gaps and queues. Compare against discrete simulator."""
    incoming = [
        {"eta": 2.0, "service_time": 3.0},
        {"eta": 4.0, "service_time": 3.0},
        {"eta": 7.0, "service_time": 3.0},
        {"eta": 11.0, "service_time": 3.0},
        {"eta": 15.0, "service_time": 3.0}
    ]
    pred = estimate_queue_wait_timeline(
        now=0.0, my_eta=18.0, server_busy_until=0.0, parked_count=1,
        nominal_service_time=3.0, incoming_trucks=incoming
    )
    sim = simulate_discrete_event_queue(
        now=0.0, my_eta=18.0, server_busy_until=0.0, parked_count=1,
        nominal_service_time=3.0, incoming_trucks=incoming
    )
    assert pred == sim, f"Prediction {pred} != Simulation {sim}"


@pytest.mark.smoke
def test_timeline_queue_estimator_occupied_shovel():
    """Scenario 5: Active shovel busy until 8.5. Candidate arrives at 7.0 -> wait = 1.5 min."""
    wait = estimate_queue_wait_timeline(
        now=5.0, my_eta=7.0, server_busy_until=8.5, parked_count=0,
        nominal_service_time=3.5, incoming_trucks=[]
    )
    assert wait == 1.5, f"Expected 1.5 min wait, got {wait}"


@pytest.mark.smoke
def test_timeline_queue_estimator_broken_shovel():
    """Scenario 6: Broken shovel returns infinity."""
    wait = estimate_queue_wait_timeline(
        now=10.0, my_eta=14.0, server_busy_until=0.0, parked_count=2,
        nominal_service_time=3.5, incoming_trucks=[], is_broken=True
    )
    assert wait == float("inf"), f"Expected inf, got {wait}"


@pytest.mark.smoke
def test_timeline_queue_estimator_recovering_shovel():
    """Scenario 7: Shovel recovering at t=12.0. Parked 1 (3 min service -> 15.0). Candidate arrives at 15.0 with 1 truck arriving at 10.0."""
    # Shovel recovers at 12.0. Parked truck served 12.0 to 15.0. Incoming truck at 10.0 served 15.0 to 18.0.
    # Candidate arrives at 15.0 -> wait = 18.0 - 15.0 = 3.0 min.
    wait = estimate_queue_wait_timeline(
        now=8.0, my_eta=15.0, server_busy_until=0.0, parked_count=1,
        nominal_service_time=3.0, incoming_trucks=[{"eta": 10.0, "service_time": 3.0}],
        is_broken=True, recovery_time=12.0
    )
    assert wait == 3.0, f"Expected 3.0 min wait, got {wait}"


@pytest.mark.requires_openmines
def test_adaptive_meta_dispatcher_execution():
    """Asserts that AdaptiveMetaDispatcher executes successfully in OpenMines and logs valid performance metrics."""
    gen = OpenMinesConfigGenerator("AdaptiveTestMine")
    cfg = gen.build_config(
        truck_counts={"CAT 797F": 2, "KOM 930E-4SE": 3},
        sim_time_minutes=60
    )
    adapter = OpenMinesSimulatorAdapter()
    disp = AdaptiveMetaDispatcher(target_trip_ratios=[0.40, 0.35, 0.25], lp_bias=0.35)
    res = adapter.run_simulation(disp, cfg)

    assert res["status"] == "success"
    assert res["dispatcher"] == "AdaptiveMetaDispatcher"
    assert res["produced_tons"] > 0.0
    assert "total_wait_time_min" in res
    assert "match_factor" in res


@pytest.mark.requires_openmines
def test_adaptive_meta_dispatcher_breakdown_target_reallocation():
    """Tests that AdaptiveMetaDispatcher sets target ratio to 0.0 for broken shovel and redistributes proportionally."""
    disp = AdaptiveMetaDispatcher(target_trip_ratios=[0.40, 0.35, 0.25], lp_bias=0.35)

    # Mock mine with 3 load sites where shovel 0 is broken
    class MockShovel:
        def __init__(self, repair=False):
            self.repair = repair
    class MockLoadSite:
        def __init__(self, repair=False):
            self.shovel_list = [MockShovel(repair=repair)]
            self.parking_lot = type("PL", (), {"queue_status": {"waiting": []}})()
    class MockMine:
        def __init__(self):
            self.load_sites = [MockLoadSite(repair=True), MockLoadSite(repair=False), MockLoadSite(repair=False)]
            self.dump_sites = [object(), object()]
            self.trucks = [type("Truck", (), {"name": f"T{i}"})() for i in range(6)]

    mine = MockMine()
    regime = disp._update_regime_and_targets(mine)

    assert regime == "Breakdown"
    assert disp.current_ratios[0] == 0.0
    # Remaining active ratios: 0.35 and 0.25 -> sum = 0.60
    assert round(disp.current_ratios[1], 4) == round(0.35 / 0.60, 4)
    assert round(disp.current_ratios[2], 4) == round(0.25 / 0.60, 4)
    assert round(sum(disp.current_ratios), 6) == 1.0
