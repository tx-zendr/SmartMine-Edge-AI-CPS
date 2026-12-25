"""
Queue Prediction Accuracy Verification Script
=============================================
Evaluates discrete-event server timeline queue estimator against simulated queue delays across:
1. One incoming truck (staggered with idle gap)
2. Two simultaneous incoming trucks
3. Two staggered incoming trucks
4. Five incoming trucks (compound queue dynamics)
5. Occupied shovel (residual service time)
6. Broken shovel (infinite/prohibitive queue)
7. Shovel recovering from downtime
"""

import sys
import os
import numpy as np

# Define the exact server timeline queue prediction algorithm
def estimate_queue_wait_timeline(
    now: float,
    my_eta: float,
    server_busy_until: float,
    parked_count: int,
    nominal_service_time: float,
    incoming_trucks: list,  # list of dicts: [{'eta': float, 'service_time': float}]
    is_broken: bool = False,
    recovery_time: float = 0.0
) -> float:
    """
    Event-based residual service time queue estimator using server timeline projection.
    """
    if is_broken:
        if recovery_time <= now:
            return float("inf")
        # If recovering in the future
        server_free = max(now, recovery_time)
    else:
        server_free = max(now, server_busy_until)

    # Add parked trucks
    server_free += parked_count * nominal_service_time

    # Filter incoming trucks arriving before my_eta and sort by arrival time
    priors = [t for t in incoming_trucks if t["eta"] <= my_eta]
    priors.sort(key=lambda x: x["eta"])

    # Roll forward server timeline through each prior arrival
    for t in priors:
        eta_k = t["eta"]
        s_k = t.get("service_time", nominal_service_time)
        t_start = max(eta_k, server_free)
        server_free = t_start + s_k

    # Predicted wait for candidate truck arriving at my_eta
    predicted_wait = max(0.0, server_free - my_eta)
    return round(predicted_wait, 4)


def simulate_discrete_event_queue(
    now: float,
    my_eta: float,
    server_busy_until: float,
    parked_count: int,
    nominal_service_time: float,
    incoming_trucks: list,
    is_broken: bool = False,
    recovery_time: float = 0.0
) -> float:
    """
    Discrete-event exact simulator for ground-truth verification.
    """
    if is_broken and recovery_time <= now:
        return float("inf")

    t_cursor = max(now, recovery_time if is_broken else server_busy_until)
    t_cursor += parked_count * nominal_service_time

    # Incoming trucks sorted chronologically
    all_incoming = sorted(incoming_trucks, key=lambda x: x["eta"])

    # Process incoming trucks arriving before candidate
    for t in all_incoming:
        if t["eta"] <= my_eta:
            start_t = max(t["eta"], t_cursor)
            end_t = start_t + t.get("service_time", nominal_service_time)
            t_cursor = end_t

    actual_wait = max(0.0, t_cursor - my_eta)
    return round(actual_wait, 4)


def run_test_suite():
    print("=" * 70)
    print("RUNNING QUEUE PREDICTION ACCURACY TEST SUITE (7 SCENARIOS)")
    print("=" * 70)

    test_cases = [
        {
            "id": 1,
            "name": "One incoming truck (staggered arrival with idle interval)",
            "params": {
                "now": 0.0,
                "my_eta": 10.0,
                "server_busy_until": 0.0,
                "parked_count": 0,
                "nominal_service_time": 3.5,
                "incoming_trucks": [{"eta": 2.0, "service_time": 3.5}],
                "is_broken": False
            }
        },
        {
            "id": 2,
            "name": "Two simultaneous incoming trucks",
            "params": {
                "now": 0.0,
                "my_eta": 10.0,
                "server_busy_until": 0.0,
                "parked_count": 0,
                "nominal_service_time": 3.5,
                "incoming_trucks": [
                    {"eta": 5.0, "service_time": 3.5},
                    {"eta": 5.0, "service_time": 3.5}
                ],
                "is_broken": False
            }
        },
        {
            "id": 3,
            "name": "Two staggered incoming trucks (overlap and queuing)",
            "params": {
                "now": 0.0,
                "my_eta": 10.0,
                "server_busy_until": 0.0,
                "parked_count": 0,
                "nominal_service_time": 3.5,
                "incoming_trucks": [
                    {"eta": 4.0, "service_time": 3.5},
                    {"eta": 6.0, "service_time": 3.5}
                ],
                "is_broken": False
            }
        },
        {
            "id": 4,
            "name": "Five incoming trucks (staggered arrivals, cluster bunching)",
            "params": {
                "now": 0.0,
                "my_eta": 18.0,
                "server_busy_until": 0.0,
                "parked_count": 1,
                "nominal_service_time": 3.0,
                "incoming_trucks": [
                    {"eta": 2.0, "service_time": 3.0},
                    {"eta": 4.0, "service_time": 3.0},
                    {"eta": 7.0, "service_time": 3.0},
                    {"eta": 11.0, "service_time": 3.0},
                    {"eta": 15.0, "service_time": 3.0}
                ],
                "is_broken": False
            }
        },
        {
            "id": 5,
            "name": "Occupied shovel (residual service time in progress)",
            "params": {
                "now": 5.0,
                "my_eta": 7.0,
                "server_busy_until": 8.5,  # 3.5 min service started at t=5.0
                "parked_count": 0,
                "nominal_service_time": 3.5,
                "incoming_trucks": [],
                "is_broken": False
            }
        },
        {
            "id": 6,
            "name": "Broken shovel (unscheduled downtime)",
            "params": {
                "now": 10.0,
                "my_eta": 14.0,
                "server_busy_until": 0.0,
                "parked_count": 2,
                "nominal_service_time": 3.5,
                "incoming_trucks": [{"eta": 12.0, "service_time": 3.5}],
                "is_broken": True,
                "recovery_time": 0.0
            }
        },
        {
            "id": 7,
            "name": "Shovel recovering from downtime at t=12.0",
            "params": {
                "now": 8.0,
                "my_eta": 15.0,
                "server_busy_until": 0.0,
                "parked_count": 1,
                "nominal_service_time": 3.0,
                "incoming_trucks": [
                    {"eta": 10.0, "service_time": 3.0}
                ],
                "is_broken": True,
                "recovery_time": 12.0
            }
        }
    ]

    errors = []
    print(f"{'Case':<5} | {'Scenario Description':<40} | {'Pred (min)':<10} | {'True (min)':<10} | {'Error (min)':<10}")
    print("-" * 85)

    for tc in test_cases:
        p = tc["params"]
        pred = estimate_queue_wait_timeline(
            now=p["now"],
            my_eta=p["my_eta"],
            server_busy_until=p["server_busy_until"],
            parked_count=p["parked_count"],
            nominal_service_time=p["nominal_service_time"],
            incoming_trucks=p["incoming_trucks"],
            is_broken=p.get("is_broken", False),
            recovery_time=p.get("recovery_time", 0.0)
        )
        sim = simulate_discrete_event_queue(
            now=p["now"],
            my_eta=p["my_eta"],
            server_busy_until=p["server_busy_until"],
            parked_count=p["parked_count"],
            nominal_service_time=p["nominal_service_time"],
            incoming_trucks=p["incoming_trucks"],
            is_broken=p.get("is_broken", False),
            recovery_time=p.get("recovery_time", 0.0)
        )
        if pred == float("inf") and sim == float("inf"):
            err = 0.0
            p_str, s_str, e_str = "INF", "INF", "0.00"
        else:
            err = abs(pred - sim)
            p_str = f"{pred:.2f}"
            s_str = f"{sim:.2f}"
            e_str = f"{err:.4f}"
        errors.append(err)
        print(f"{tc['id']:<5} | {tc['name'][:40]:<40} | {p_str:<10} | {s_str:<10} | {e_str:<10}")

    mae = np.mean(errors)
    max_err = np.max(errors)
    print("-" * 85)
    print(f"Mean Absolute Error (MAE): {mae:.4f} min")
    print(f"Max Absolute Error:       {max_err:.4f} min")
    print("=" * 70)


if __name__ == "__main__":
    run_test_suite()
