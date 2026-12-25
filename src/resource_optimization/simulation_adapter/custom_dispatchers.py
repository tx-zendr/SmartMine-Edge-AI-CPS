"""
OpenMines Dispatch Policies & Custom Algorithm Adapters
========================================================
Implements custom dispatch policies inheriting from openmines.src.dispatcher.BaseDispatcher:
1. DedicatedBaselineDispatcher: static dedicated baseline assignment
2. DynamicShortestQueueDispatcher (DSQ): real-time queue-length & transit minimization
3. LPGuidedRateDispatcher: upper-level rate deficit matching & starvation avoidance
4. CorrectedLPGuidedDispatcher: discrete-event timeline queue projection & calibrated lookahead
5. AdaptiveMetaDispatcher: multi-regime autonomous dispatcher handling nominal, breakdown, and congestion
"""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np

try:
    from openmines.src.dispatcher import BaseDispatcher
    from openmines.src.load_site import LoadSite
    from openmines.src.dump_site import DumpSite
    OPENMINES_AVAILABLE = True
except ImportError:
    class BaseDispatcher:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            raise ImportError(
                "openmines==0.2.0 is required for OpenMines dispatch policies. "
                "Install it in an isolated environment per docs/INSTALLATION_GUIDE.md."
            )

    class LoadSite:  # type: ignore[no-redef]
        pass

    class DumpSite:  # type: ignore[no-redef]
        pass

    OPENMINES_AVAILABLE = False


def estimate_site_timeline_wait(
    mine,
    target_site,
    my_eta: float,
    nominal_service_time: float
) -> float:
    """
    Discrete-event server timeline queue estimator.
    Accurately projects queue wait by rolling forward server availability through
    currently queued trucks and chronologically sorted incoming arrivals.
    Eliminates phantom queue delays in staggered arrival scenarios.
    """
    now = mine.env.now

    if isinstance(target_site, LoadSite):
        shv = target_site.shovel_list[0] if target_site.shovel_list else None
        if not shv or getattr(shv, "repair", False):
            return float("inf")
        # Check active loading in SimPy resource
        is_busy = getattr(shv.res, "count", 0) > 0
        server_free = max(now, now + (nominal_service_time if is_busy else 0.0))
        parked = len(target_site.parking_lot.queue_status.get("waiting", []))
        server_free += parked * nominal_service_time
        eff_service = nominal_service_time
    elif isinstance(target_site, DumpSite):
        dumper = target_site.dumper_list[0] if target_site.dumper_list else None
        if not dumper:
            return float("inf")
        n_d = max(1, len(target_site.dumper_list))
        eff_service = nominal_service_time / n_d
        is_busy = getattr(dumper.res, "count", 0) > 0
        server_free = max(now, now + (eff_service if is_busy else 0.0))
        parked = len(target_site.parking_lot.queue_status.get("waiting", []))
        server_free += (parked / n_d) * eff_service
    else:
        return 0.0

    # Collect incoming trucks arriving before or at my_eta
    priors: List[Tuple[float, float]] = []
    for t in mine.trucks:
        if t.status == "moving" and t.target_location == target_site:
            their_eta = now
            for etype in ["ORDER", "INIT ORDER", "haul", "unhaul", "init"]:
                try:
                    evt = t.event_pool.get_last_event(type=etype, strict=False)
                    if evt and evt.info and evt.info.get("est_end_time"):
                        their_eta = evt.info["est_end_time"]
                        break
                except Exception:
                    pass
            if their_eta <= my_eta:
                if isinstance(target_site, LoadSite) and target_site.shovel_list:
                    shv_target = target_site.shovel_list[0]
                    s_k = (t.truck_capacity / shv_target.shovel_tons) * shv_target.shovel_cycle_time
                else:
                    s_k = eff_service
                priors.append((their_eta, s_k))

    # Sort incoming arrivals chronologically
    priors.sort(key=lambda x: x[0])

    # Roll forward server timeline
    for their_eta, s_k in priors:
        t_start = max(their_eta, server_free)
        server_free = t_start + s_k

    return max(0.0, server_free - my_eta)


class DedicatedBaselineDispatcher(BaseDispatcher):
    """
    Simulates conventional static dedicated truck-to-shovel assignments.
    Trucks are bound to specific shovels (reflecting empirical CV = 0.68 imbalance).
    """

    def __init__(self, shovel_weights: Optional[List[float]] = None):
        super().__init__()
        self.name = "DedicatedBaselineDispatcher"
        self.weights = shovel_weights or [0.50, 0.33, 0.17]
        self.truck_targets: Dict[str, int] = {}

    def _assign_truck(self, truck, mine) -> int:
        if truck.name not in self.truck_targets:
            counts = [int(w * len(mine.trucks)) for w in self.weights]
            while sum(counts) < len(mine.trucks):
                counts[0] += 1
            truck_idx = len(self.truck_targets)
            assigned = 0
            accum = 0
            for i, c in enumerate(counts):
                accum += c
                if truck_idx < accum:
                    assigned = i
                    break
            self.truck_targets[truck.name] = assigned
        return self.truck_targets[truck.name]

    def give_init_order(self, truck, mine) -> int:
        return self._assign_truck(truck, mine)

    def give_haul_order(self, truck, mine) -> int:
        # Python hash() varies across processes even with the same simulation seed.
        from zlib import crc32
        return crc32(str(truck.name).encode("utf-8")) % len(mine.dump_sites)

    def give_back_order(self, truck, mine) -> int:
        return self._assign_truck(truck, mine)


class DynamicShortestQueueDispatcher(BaseDispatcher):
    """
    Dynamic Shortest Queue (DSQ) dispatcher:
    Evaluates waiting trucks + approaching trucks to balance shovel starvation and queueing.
    """

    def __init__(self):
        super().__init__()
        self.name = "DynamicShortestQueueDispatcher"

    def _pick_best_load_site(self, truck, mine) -> int:
        best_site_idx = 0
        min_queue_score = float("inf")

        for idx, load_site in enumerate(mine.load_sites):
            shv = load_site.shovel_list[0] if load_site.shovel_list else None
            if not shv or getattr(shv, "repair", False):
                continue
            service = (truck.truck_capacity / shv.shovel_tons) * shv.shovel_cycle_time
            waiting = len(load_site.parking_lot.queue_status.get("waiting", []))
            est_wait = waiting * service
            if est_wait < min_queue_score:
                min_queue_score = est_wait
                best_site_idx = idx

        return best_site_idx

    def give_init_order(self, truck, mine) -> int:
        return self._pick_best_load_site(truck, mine)

    def give_haul_order(self, truck, mine) -> int:
        best_dump_idx = 0
        min_dump_wait = float("inf")
        for idx, dump_site in enumerate(mine.dump_sites):
            waiting = len(dump_site.parking_lot.queue_status.get("waiting", []))
            dumper = dump_site.dumper_list[0] if dump_site.dumper_list else None
            dump_time = dumper.dump_time if dumper else 1.5
            n_d = max(1, len(dump_site.dumper_list))
            est_wait = (waiting / n_d) * dump_time
            if est_wait < min_dump_wait:
                min_dump_wait = est_wait
                best_dump_idx = idx
        return best_dump_idx

    def give_back_order(self, truck, mine) -> int:
        return self._pick_best_load_site(truck, mine)


class LPGuidedRateDispatcher(BaseDispatcher):
    """
    Two-Stage Optimization Dispatcher:
    Stage 1 calculates target production rates r* via LP flow balancing.
    Stage 2 steers empty trucks toward benches with highest rate deficits.
    """

    def __init__(self, target_trip_ratios: Optional[List[float]] = None):
        super().__init__()
        self.name = "LPGuidedRateDispatcher"
        self.target_ratios = target_trip_ratios or [0.40, 0.35, 0.25]
        self.serviced_counts = {}

    def _pick_deficit_load_site(self, truck, mine) -> int:
        n_sites = len(mine.load_sites)
        for i in range(n_sites):
            if i not in self.serviced_counts:
                self.serviced_counts[i] = 0

        total_trips = max(1, sum(self.serviced_counts.values()))
        observed_ratios = [self.serviced_counts[i] / total_trips for i in range(n_sites)]

        def score(i):
            load_site = mine.load_sites[i]
            shv = load_site.shovel_list[0] if load_site.shovel_list else None
            if not shv or getattr(shv, "repair", False):
                return -float("inf")
            waiting = len(load_site.parking_lot.queue_status.get("waiting", []))
            target_r = self.target_ratios[i] if i < len(self.target_ratios) else (1.0 / n_sites)
            deficit = target_r - observed_ratios[i]
            return deficit - (waiting * 0.15)

        best_idx = max(range(n_sites), key=score)
        self.serviced_counts[best_idx] += 1
        return best_idx

    def give_init_order(self, truck, mine) -> int:
        return self._pick_deficit_load_site(truck, mine)

    def give_haul_order(self, truck, mine) -> int:
        best_dump_idx = 0
        min_wait = float("inf")
        for idx, dump in enumerate(mine.dump_sites):
            wait = len(dump.parking_lot.queue_status.get("waiting", []))
            if wait < min_wait:
                min_wait = wait
                best_dump_idx = idx
        return best_dump_idx

    def give_back_order(self, truck, mine) -> int:
        return self._pick_deficit_load_site(truck, mine)


class CorrectedLPGuidedDispatcher(BaseDispatcher):
    """
    Corrected Two-Stage Dynamic Dispatcher:
    Stage 1: LP-derived trip ratios set long-term capacity targets and primary truck routes.
    Stage 2: Dynamic online selection evaluates travel time, residual queue via discrete-event
             timeline projection, and calibrated return travel.
    """
    def __init__(self, target_trip_ratios: Optional[List[float]] = None, lp_bias: float = 0.35):
        super().__init__()
        self.name = "CorrectedLPGuidedDispatcher"
        self.target_ratios = target_trip_ratios or [0.3908, 0.3908, 0.2184]
        self.lp_bias = lp_bias
        self.truck_targets: Dict[str, tuple] = {}

    def _assign_initial_targets(self, mine):
        if self.truck_targets:
            return
        trucks = mine.trucks
        counts = [int(round(r * len(trucks))) for r in self.target_ratios]
        while sum(counts) < len(trucks):
            counts[0] += 1
        while sum(counts) > len(trucks):
            counts[np.argmax(counts)] -= 1

        idx = 0
        for ls_idx, count in enumerate(counts):
            for _ in range(count):
                if idx < len(trucks):
                    t = trucks[idx]
                    ds_idx = idx % len(mine.dump_sites)
                    self.truck_targets[t.name] = (ls_idx, ds_idx)
                    idx += 1

    def _get_incoming_wait(self, mine, target_site, my_eta: float) -> float:
        """Backward-compatible helper redirecting to timeline queue estimation."""
        if isinstance(target_site, LoadSite) and target_site.shovel_list:
            shv = target_site.shovel_list[0]
            service = (mine.trucks[0].truck_capacity / shv.shovel_tons) * shv.shovel_cycle_time if mine.trucks else 3.5
        elif isinstance(target_site, DumpSite) and target_site.dumper_list:
            service = target_site.dumper_list[0].dump_time
        else:
            service = 3.5
        return estimate_site_timeline_wait(mine, target_site, my_eta, service)

    def give_init_order(self, truck, mine) -> int:
        self._assign_initial_targets(mine)
        assigned_ls, _ = self.truck_targets.get(truck.name, (0, 0))
        scores = []
        for j, ls in enumerate(mine.load_sites):
            shv = ls.shovel_list[0] if ls.shovel_list else None
            if not shv or getattr(shv, "repair", False):
                scores.append(float("inf"))
                continue
            dist = mine.road.charging_to_load[j]
            travel = 60.0 * dist / truck.truck_speed
            eta = mine.env.now + travel
            service = (truck.truck_capacity / shv.shovel_tons) * shv.shovel_cycle_time
            timeline_wait = estimate_site_timeline_wait(mine, ls, eta, service)
            s = travel + timeline_wait + service
            if j == assigned_ls:
                s *= (1.0 - self.lp_bias)
            scores.append(s)
        return int(np.argmin(scores))

    def give_haul_order(self, truck, mine) -> int:
        self._assign_initial_targets(mine)
        ls_idx = mine.load_sites.index(truck.current_location)
        assigned_ls, assigned_ds = self.truck_targets.get(truck.name, (0, 0))
        scores = []
        for k, ds in enumerate(mine.dump_sites):
            dumper = ds.dumper_list[0] if ds.dumper_list else None
            if not dumper:
                scores.append(float("inf"))
                continue
            dist = mine.road.l2d_road_matrix[ls_idx, k]
            travel = 60.0 * dist / truck.truck_speed
            eta = mine.env.now + travel
            dump_time = dumper.dump_time
            timeline_wait = estimate_site_timeline_wait(mine, ds, eta, dump_time)
            # Calibrated target-bench return distance lookahead (avoids asymmetric dump starvation)
            ret_dist = mine.road.d2l_road_matrix[assigned_ls, k]
            ret_travel = 60.0 * ret_dist / truck.truck_speed
            s = travel + timeline_wait + dump_time + 0.05 * ret_travel
            if k == assigned_ds:
                s *= (1.0 - self.lp_bias)
            scores.append(s)
        return int(np.argmin(scores))

    def give_back_order(self, truck, mine) -> int:
        self._assign_initial_targets(mine)
        ds_idx = mine.dump_sites.index(truck.current_location)
        assigned_ls, _ = self.truck_targets.get(truck.name, (0, 0))
        scores = []
        for j, ls in enumerate(mine.load_sites):
            shv = ls.shovel_list[0] if ls.shovel_list else None
            if not shv or getattr(shv, "repair", False):
                scores.append(float("inf"))
                continue
            dist = mine.road.d2l_road_matrix[j, ds_idx]
            travel = 60.0 * dist / truck.truck_speed
            eta = mine.env.now + travel
            service = (truck.truck_capacity / shv.shovel_tons) * shv.shovel_cycle_time
            timeline_wait = estimate_site_timeline_wait(mine, ls, eta, service)
            s = travel + timeline_wait + service
            if j == assigned_ls:
                s *= (1.0 - self.lp_bias)
            scores.append(s)
        return int(np.argmin(scores))


class AdaptiveMetaDispatcher(BaseDispatcher):
    """
    Adaptive Meta-Dispatcher for Autonomous Dynamic Haulage Routing:
    Continuously monitors mining state and dynamically switches between operational regimes:

    1. Regime A (Breakdown / Shovel Unavailability):
       Detected when one or more shovels fail (repair == True).
       Action: Rebalances LP targets setting 0.0 flow to broken shovels and redistributing
       target capacities proportionally across operational shovels.

    2. Regime B (High Congestion / Bottleneck):
       Detected when maximum queue length at any active bench exceeds threshold (L_q >= 3).
       Action: Engages Dynamic Shortest Queue (DSQ) smoothing with timeline projection
       to bypass congested benches.

    3. Regime C (Nominal Steady State):
       Detected during balanced operations.
       Action: LP-guided rate matching combined with discrete-event timeline queue projection.
    """

    def __init__(
        self,
        target_trip_ratios: Optional[List[float]] = None,
        lp_bias: float = 0.35,
        congestion_threshold: int = 3
    ):
        super().__init__()
        self.name = "AdaptiveMetaDispatcher"
        self.nominal_ratios = target_trip_ratios or [0.3908, 0.3908, 0.2184]
        self.current_ratios = list(self.nominal_ratios)
        self.lp_bias = lp_bias
        self.congestion_threshold = congestion_threshold
        self.truck_targets: Dict[str, tuple] = {}
        self.last_breakdown_state: Optional[List[bool]] = None

    def _update_regime_and_targets(self, mine) -> str:
        n = len(mine.load_sites)
        breakdown_state = [
            bool(not ls.shovel_list or getattr(ls.shovel_list[0], "repair", False))
            for ls in mine.load_sites
        ]

        # Detect change in breakdown state
        if self.last_breakdown_state != breakdown_state:
            self.last_breakdown_state = breakdown_state
            active_indices = [i for i, broken in enumerate(breakdown_state) if not broken]
            if active_indices:
                total_active = sum(self.nominal_ratios[i] for i in active_indices)
                new_ratios = [0.0] * n
                for i in active_indices:
                    new_ratios[i] = (
                        self.nominal_ratios[i] / total_active if total_active > 0 else 1.0 / len(active_indices)
                    )
                self.current_ratios = new_ratios
            else:
                self.current_ratios = [1.0 / n] * n

            # Reassign truck targets under updated ratios
            self.truck_targets.clear()

        if any(breakdown_state):
            return "Breakdown"

        # Check for queue congestion
        for ls in mine.load_sites:
            q_len = len(ls.parking_lot.queue_status.get("waiting", []))
            if q_len >= self.congestion_threshold:
                return "Congestion"

        return "Nominal"

    def _assign_targets_if_needed(self, mine):
        if self.truck_targets:
            return
        trucks = mine.trucks
        counts = [int(round(r * len(trucks))) for r in self.current_ratios]
        while sum(counts) < len(trucks):
            counts[np.argmax(self.current_ratios)] += 1
        while sum(counts) > len(trucks):
            counts[np.argmax(counts)] -= 1

        idx = 0
        for ls_idx, count in enumerate(counts):
            for _ in range(count):
                if idx < len(trucks):
                    t = trucks[idx]
                    ds_idx = idx % len(mine.dump_sites)
                    self.truck_targets[t.name] = (ls_idx, ds_idx)
                    idx += 1

    def give_init_order(self, truck, mine) -> int:
        regime = self._update_regime_and_targets(mine)
        self._assign_targets_if_needed(mine)
        assigned_ls, _ = self.truck_targets.get(truck.name, (0, 0))

        scores = []
        for j, ls in enumerate(mine.load_sites):
            shv = ls.shovel_list[0] if ls.shovel_list else None
            if not shv or getattr(shv, "repair", False):
                scores.append(float("inf"))
                continue
            dist = mine.road.charging_to_load[j]
            travel = 60.0 * dist / truck.truck_speed
            eta = mine.env.now + travel
            service = (truck.truck_capacity / shv.shovel_tons) * shv.shovel_cycle_time
            timeline_wait = estimate_site_timeline_wait(mine, ls, eta, service)
            s = travel + timeline_wait + service
            if regime == "Nominal" and j == assigned_ls:
                s *= (1.0 - self.lp_bias)
            elif regime == "Breakdown" and j == assigned_ls:
                s *= (1.0 - self.lp_bias * 0.8)
            scores.append(s)
        return int(np.argmin(scores))

    def give_haul_order(self, truck, mine) -> int:
        regime = self._update_regime_and_targets(mine)
        self._assign_targets_if_needed(mine)
        ls_idx = mine.load_sites.index(truck.current_location)
        assigned_ls, assigned_ds = self.truck_targets.get(truck.name, (0, 0))

        scores = []
        for k, ds in enumerate(mine.dump_sites):
            dumper = ds.dumper_list[0] if ds.dumper_list else None
            if not dumper:
                scores.append(float("inf"))
                continue
            dist = mine.road.l2d_road_matrix[ls_idx, k]
            travel = 60.0 * dist / truck.truck_speed
            eta = mine.env.now + travel
            dump_time = dumper.dump_time
            timeline_wait = estimate_site_timeline_wait(mine, ds, eta, dump_time)
            ret_dist = mine.road.d2l_road_matrix[assigned_ls, k]
            ret_travel = 60.0 * ret_dist / truck.truck_speed
            s = travel + timeline_wait + dump_time + 0.05 * ret_travel
            if regime in ["Nominal", "Breakdown"] and k == assigned_ds:
                s *= (1.0 - self.lp_bias)
            scores.append(s)
        return int(np.argmin(scores))

    def give_back_order(self, truck, mine) -> int:
        regime = self._update_regime_and_targets(mine)
        self._assign_targets_if_needed(mine)
        ds_idx = mine.dump_sites.index(truck.current_location)
        assigned_ls, _ = self.truck_targets.get(truck.name, (0, 0))

        scores = []
        for j, ls in enumerate(mine.load_sites):
            shv = ls.shovel_list[0] if ls.shovel_list else None
            if not shv or getattr(shv, "repair", False):
                scores.append(float("inf"))
                continue
            dist = mine.road.d2l_road_matrix[j, ds_idx]
            travel = 60.0 * dist / truck.truck_speed
            eta = mine.env.now + travel
            service = (truck.truck_capacity / shv.shovel_tons) * shv.shovel_cycle_time
            timeline_wait = estimate_site_timeline_wait(mine, ls, eta, service)
            s = travel + timeline_wait + service
            if regime == "Nominal" and j == assigned_ls:
                s *= (1.0 - self.lp_bias)
            elif regime == "Breakdown" and j == assigned_ls:
                s *= (1.0 - self.lp_bias * 0.8)
            scores.append(s)
        return int(np.argmin(scores))
