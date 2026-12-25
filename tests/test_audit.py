import pytest
from src.resource_optimization.optimization.optimizer import FleetCapacityLPOptimizer


@pytest.mark.smoke
def test_tiny_rate_keeps_capacity_and_ratios():
    result = FleetCapacityLPOptimizer(10, [0.0006], [60]).solve(1)
    assert result["optimal_trip_rates_per_hr"] == [0.0006]
    assert result["target_trip_ratios"] == [1.0]


@pytest.mark.smoke
@pytest.mark.parametrize("availability", [[2], [-1], [float("nan")], [1, 1]])
def test_invalid_capacity(availability):
    with pytest.raises(ValueError):
        FleetCapacityLPOptimizer(10, [1], [60]).solve(1, availability)


@pytest.mark.smoke
def test_bench_contract():
    from scripts.bench import packet
    data = packet("1024,0,0,1,25")
    assert data["sensors"]["az_g"] == 1
    assert data["machine_id"] == "BENCH_01"
    for frame in ["-1,0,0,1,25", "1,nan,0,1,25", "0,0", "0,0,0,1,inf"]:
        with pytest.raises(ValueError):
            packet(frame)


@pytest.mark.requires_openmines
def test_static_dump_target():
    from types import SimpleNamespace
    from src.resource_optimization.simulation_adapter.custom_dispatchers import DedicatedBaselineDispatcher
    from zlib import crc32
    dispatcher = DedicatedBaselineDispatcher()
    result = DedicatedBaselineDispatcher.give_haul_order(dispatcher,
        SimpleNamespace(name="truckA"), SimpleNamespace(dump_sites=[1,2,3]))
    assert result == crc32(b"truckA") % 3
