"""
SmartMine Edge AI-CPS: Predictive Maintenance (PM) to Resource Optimization (RO) Integration Layer.
====================================================================================================
Specification: SPEC-CPS-PMRO-001 (docs/specifications/PM_TO_RO_INTEGRATION_SPECIFICATION.md)
Module: apps.resource_opt.pm_integration

Bridges equipment condition diagnostics (Vibration CBM, Percussion Rock Drill, CFG-42 Centrifuge)
with mining resource allocation (HiGHS LP Flow Optimizer, OpenMines/SimPy Simulation, Match Factor).

Core Components:
1. EquipmentMapper: Component-level sensor ID -> Canonical fleet equipment ID resolution.
2. PMPredictionPayload: Standardized, validated telemetry prediction contract.
3. DataFreshnessValidator: Ingestion staleness boundary and monotonic sequence protection.
4. PMHealthStateStore: Thread-safe in-memory cache tracking real-time asset health states.
5. HealthAwareConstraintEngine: Translates health metrics into mathematical RO constraints.
6. PMROIntegrationManager: Central coordinator with audit logging, toggle controls, and LP adapters.
"""

import math
import uuid
import threading
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from enum import Enum
from typing import Dict, Any, List, Optional, Tuple, Union

logger = logging.getLogger("SmartMine_PM_RO_Integration")


# =============================================================================
# ENUMS & CONSTANTS
# =============================================================================

class UnknownEquipmentPolicy(str, Enum):
    REJECT = "REJECT"                    # Raise exception on unknown ID
    SAFE_FALLBACK = "SAFE_FALLBACK"      # Log warning, return safe neutral state


class MissingDataPolicy(str, Enum):
    CONSERVATIVE = "CONSERVATIVE"        # Apply small safety derate (e.g. 10%)
    NEUTRAL_DEFAULT = "NEUTRAL_DEFAULT"  # Use nominal RO parameters, flag unmonitored


class EquipmentCategory(str, Enum):
    HAUL_TRUCK = "HAUL_TRUCK"
    SHOVEL = "SHOVEL"
    DRILL_RIG = "DRILL_RIG"
    CENTRIFUGE = "CENTRIFUGE"
    CRUSHER = "CRUSHER"


DEFAULT_STALENESS_SECONDS = 1800.0  # 30 minutes nominal freshness window


# =============================================================================
# EXCEPTIONS
# =============================================================================

class PMROIntegrationError(Exception):
    """Base exception for PM-to-RO integration layer."""
    pass


class UnknownEquipmentError(PMROIntegrationError):
    """Raised when an unregistered PM or RO equipment ID is encountered under REJECT policy."""
    pass


class InvalidTelemetryError(PMROIntegrationError):
    """Raised when incoming PM prediction data contains NaNs, Infs, or schema violations."""
    pass


# =============================================================================
# 1. EQUIPMENT IDENTITY & HIERARCHICAL MAPPING
# =============================================================================

@dataclass
class EquipmentIdentity:
    canonical_id: str
    category: EquipmentCategory
    model_name: str
    nominal_capacity: float  # Tonnes for trucks, m3 for shovels
    subsystems: List[str] = field(default_factory=list)


class EquipmentMapper:
    """
    Maintains an explicit, validated bidirectional mapping between
    subsystem sensor asset IDs and canonical fleet equipment entities.
    """

    def __init__(self, unknown_policy: UnknownEquipmentPolicy = UnknownEquipmentPolicy.SAFE_FALLBACK):
        self.unknown_policy = unknown_policy
        self._asset_to_canonical: Dict[str, str] = {}
        self._canonical_registry: Dict[str, EquipmentIdentity] = {}
        self._lock = threading.RLock()
        self._seed_default_mappings()

    def _seed_default_mappings(self):
        """Populates authentic equipment mappings based on project evidence."""
        # Haul Trucks (18-truck fleet topology)
        truck_specs = [
            ("TRK-01", "KOM_980E", 360.0), ("TRK-02", "KOM_980E", 360.0),
            ("TRK-03", "CAT_797F", 363.0), ("TRK-04", "CAT_797F", 363.0),
            ("TRK-05", "KOM_930E", 290.0), ("TRK-06", "KOM_930E", 290.0),
            ("TRK-07", "KOM_980E", 360.0), ("TRK-08", "KOM_980E", 360.0),
            ("TRK-09", "CAT_797F", 363.0), ("TRK-10", "CAT_797F", 363.0),
            ("TRK-11", "KOM_930E", 290.0), ("TRK-12", "KOM_930E", 290.0),
            ("TRK-13", "KOM_980E", 360.0), ("TRK-14", "KOM_980E", 360.0),
            ("TRK-15", "CAT_797F", 363.0), ("TRK-16", "CAT_797F", 363.0),
            ("TRK-17", "KOM_930E", 290.0), ("TRK-18", "KOM_930E", 290.0)
        ]

        for cid, model, cap in truck_specs:
            self.register_equipment(
                canonical_id=cid,
                category=EquipmentCategory.HAUL_TRUCK,
                model_name=model,
                nominal_capacity=cap,
                component_aliases=[
                    f"{cid}-MTR", f"{cid}-MTR-L", f"{cid}-MTR-R", f"{cid}-GBX", f"{cid}-HYD"
                ]
            )

        # Loading Shovels (3-shovel open-pit topology)
        shovel_specs = [
            ("SH001", "P&H 4100XPC Electric Rope Shovel", 56.0, ["SH001-HOIST", "SH001-CROWD", "SH001-SWING"]),
            ("SH002", "P&H 4100XPC Electric Rope Shovel", 56.0, ["SH002-HOIST", "SH002-CROWD", "SH002-SWING"]),
            ("SH003", "CAT 6060S Hydraulic Excavator", 34.0, ["SH003-HYD", "SH003-PUMP", "SH003-BOOM"]),
            ("SH004", "CAT 7495HR Electric Rope Shovel", 52.0, ["SH004-HOIST", "SH004-CROWD"])
        ]

        for cid, model, cap, comps in shovel_specs:
            self.register_equipment(
                canonical_id=cid,
                category=EquipmentCategory.SHOVEL,
                model_name=model,
                nominal_capacity=cap,
                component_aliases=comps
            )

        # Non-haulage assets (Drill Rigs & Plant Centrifuges)
        self.register_equipment("DR-01", EquipmentCategory.DRILL_RIG, "Epiroc Pit Viper 271", 0.0, ["DR-01-PERC", "Unit 7"])
        self.register_equipment("CFG-42", EquipmentCategory.CENTRIFUGE, "Sulzer CFG-42 Potash", 0.0, ["CFG-42-ROT", "CENTRIFUGE-01"])

        # Historical / SimPy aliases
        for i in range(18):
            trk_id = f"TRK-{i+1:02d}"
            self._asset_to_canonical[f"truck_{i}"] = trk_id
            self._asset_to_canonical[f"truck_{i:02d}"] = trk_id
        for i in range(3):
            shv_id = f"SH00{i+1}"
            self._asset_to_canonical[f"shovel_{i}"] = shv_id
            self._asset_to_canonical[f"Shovel-0{i+1}"] = shv_id

    def register_equipment(
        self,
        canonical_id: str,
        category: EquipmentCategory,
        model_name: str,
        nominal_capacity: float,
        component_aliases: Optional[List[str]] = None
    ):
        """Registers a canonical equipment entity along with its component sensor aliases."""
        with self._lock:
            identity = EquipmentIdentity(
                canonical_id=canonical_id,
                category=category,
                model_name=model_name,
                nominal_capacity=nominal_capacity,
                subsystems=component_aliases or []
            )
            self._canonical_registry[canonical_id] = identity
            self._asset_to_canonical[canonical_id] = canonical_id
            if component_aliases:
                for alias in component_aliases:
                    self._asset_to_canonical[alias] = canonical_id

    def resolve_canonical_id(self, source_asset_id: str) -> Optional[str]:
        """Resolves a component or equipment ID to its canonical fleet ID."""
        with self._lock:
            cid = self._asset_to_canonical.get(source_asset_id)
            if cid is not None:
                return cid

            # Fallback fuzzy matching (e.g. TRK-01-WHEEL -> TRK-01)
            parts = source_asset_id.replace("_", "-").split("-")
            prefix = "-".join(parts[:2]) if len(parts) >= 2 else parts[0]
            if prefix in self._canonical_registry:
                return prefix

            if self.unknown_policy == UnknownEquipmentPolicy.REJECT:
                raise UnknownEquipmentError(f"Unregistered equipment or sensor asset identifier: '{source_asset_id}'")
            else:
                logger.warning(f"Unrecognized equipment asset ID: '{source_asset_id}'. Safe fallback invoked.")
                return None

    def get_identity(self, canonical_id: str) -> Optional[EquipmentIdentity]:
        with self._lock:
            return self._canonical_registry.get(canonical_id)

    def is_known(self, source_or_canonical_id: str) -> bool:
        with self._lock:
            return source_or_canonical_id in self._asset_to_canonical or source_or_canonical_id in self._canonical_registry


# =============================================================================
# 2. STANDARDIZED PM PREDICTION PAYLOAD & VALIDATION
# =============================================================================

@dataclass
class PMPredictionPayload:
    """Standardized contract representing a single PM diagnostic observation."""
    source_asset_id: str
    prediction_id: str = field(default_factory=lambda: f"PRED-{uuid.uuid4().hex[:8]}")
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    sequence_num: int = 1
    health_index: float = 1.0
    p_risk: float = 0.05
    severity_score: float = 0.2
    defect_stage: str = "Healthy"
    iso_zone: str = "Zone A"
    action_tier: str = "TIER-1: NORMAL RUN"
    confidence: float = 0.95
    cbm_interval_hours: Optional[float] = 81.3
    rul_hours: Optional[float] = None
    subsystem: str = "General"
    raw_features: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        # Validate and sanitize numeric types
        for val, name in [(self.health_index, "health_index"), (self.p_risk, "p_risk"),
                          (self.severity_score, "severity_score"), (self.confidence, "confidence")]:
            if val is not None and (math.isnan(val) or math.isinf(val)):
                raise InvalidTelemetryError(f"PM Prediction field '{name}' contains NaN or Infinite value.")

        # Clamp bounded fields
        self.health_index = float(max(0.0, min(1.0, self.health_index)))
        self.p_risk = float(max(0.0, min(1.0, self.p_risk)))
        self.severity_score = float(max(0.0, min(10.0, self.severity_score)))
        self.confidence = float(max(0.0, min(1.0, self.confidence)))

        # Ensure UTC timezone awareness on timestamp
        if self.timestamp.tzinfo is None:
            self.timestamp = self.timestamp.replace(tzinfo=timezone.utc)


# =============================================================================
# 3. FRESHNESS & MONOTONIC SEQUENCE VALIDATOR
# =============================================================================

class DataFreshnessValidator:
    """Enforces freshness deadlines and guards against out-of-order replayed packets."""

    def __init__(self, max_staleness_seconds: float = DEFAULT_STALENESS_SECONDS):
        self.max_staleness_seconds = max_staleness_seconds

    def check_freshness(self, timestamp: datetime, reference_time: Optional[datetime] = None) -> Tuple[bool, float]:
        """Returns (is_fresh, staleness_in_seconds)."""
        ref = reference_time or datetime.now(timezone.utc)
        if ref.tzinfo is None:
            ref = ref.replace(tzinfo=timezone.utc)
        delta_sec = max(0.0, (ref - timestamp).total_seconds())
        is_fresh = delta_sec <= self.max_staleness_seconds
        return is_fresh, delta_sec

    def is_out_of_order(
        self,
        new_seq: int,
        new_ts: datetime,
        last_seq: int,
        last_ts: Optional[datetime]
    ) -> bool:
        """
        Returns True if packet is stale, replayed, or delivered out-of-order.
        Sequence number must be strictly monotonic, or timestamp strictly later.
        """
        if last_ts is None:
            return False
        if new_seq <= last_seq and new_seq != 0:
            return True
        if new_ts < last_ts:
            return True
        return False


# =============================================================================
# 4. THREAD-SAFE EQUIPMENT HEALTH STATE STORE
# =============================================================================

@dataclass
class EquipmentHealthState:
    """Represents the aggregated current operational health of a fleet asset."""
    canonical_id: str
    category: EquipmentCategory
    components: Dict[str, PMPredictionPayload] = field(default_factory=dict)
    worst_health_index: float = 1.0
    max_p_risk: float = 0.05
    max_severity_score: float = 0.2
    effective_defect_stage: str = "Healthy"
    effective_iso_zone: str = "Zone A"
    effective_action_tier: str = "TIER-1: NORMAL RUN"
    mean_confidence: float = 1.0
    latest_timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    latest_sequence_num: int = 0
    is_stale: bool = False
    is_uncertain: bool = False
    state_status: str = "NOMINAL"  # NOMINAL, DEGRADED, CRITICAL, STALE, UNMONITORED


class PMHealthStateStore:
    """Thread-safe persistent in-memory repository tracking fleet health states."""

    def __init__(
        self,
        mapper: EquipmentMapper,
        freshness_validator: Optional[DataFreshnessValidator] = None,
        missing_policy: MissingDataPolicy = MissingDataPolicy.NEUTRAL_DEFAULT
    ):
        self.mapper = mapper
        self.validator = freshness_validator or DataFreshnessValidator()
        self.missing_policy = missing_policy
        self._states: Dict[str, EquipmentHealthState] = {}
        self._lock = threading.RLock()

    def update_with_prediction(
        self,
        payload: PMPredictionPayload,
        reference_time: Optional[datetime] = None
    ) -> bool:
        """
        Ingests a verified PM prediction payload, validates sequence order,
        aggregates component health into the parent equipment, and returns success boolean.
        """
        canonical_id = self.mapper.resolve_canonical_id(payload.source_asset_id)
        if canonical_id is None:
            logger.warning(f"Discarding PM prediction for unmapped asset: {payload.source_asset_id}")
            return False

        identity = self.mapper.get_identity(canonical_id)
        category = identity.category if identity else EquipmentCategory.HAUL_TRUCK

        with self._lock:
            state = self._states.get(canonical_id)
            if state is None:
                state = EquipmentHealthState(canonical_id=canonical_id, category=category)
                self._states[canonical_id] = state

            # Check for out-of-order or duplicate packet
            if self.validator.is_out_of_order(
                new_seq=payload.sequence_num,
                new_ts=payload.timestamp,
                last_seq=state.latest_sequence_num,
                last_ts=state.latest_timestamp if state.latest_sequence_num > 0 else None
            ):
                logger.info(f"Discarding out-of-order or duplicate telemetry packet: seq={payload.sequence_num}, ts={payload.timestamp}")
                return False

            # Update component dictionary
            state.components[payload.source_asset_id] = payload
            state.latest_sequence_num = max(state.latest_sequence_num, payload.sequence_num)
            state.latest_timestamp = payload.timestamp

            # Re-aggregate worst-component metrics
            comps = list(state.components.values())
            state.worst_health_index = min(c.health_index for c in comps)
            state.max_p_risk = max(c.p_risk for c in comps)
            state.max_severity_score = max(c.severity_score for c in comps)
            state.mean_confidence = sum(c.confidence for c in comps) / len(comps)

            # Assign worst-stage
            stage_order = {"Healthy": 0, "Incipient Pitting": 1, "Moderate Pitting": 2, "Severe Spalling": 3}
            worst_stage = max((c.defect_stage for c in comps), key=lambda s: stage_order.get(s, 0))
            state.effective_defect_stage = worst_stage

            iso_order = {"Zone A": 0, "Zone B": 1, "Zone C": 2, "Zone D": 3}
            worst_iso = max((c.iso_zone for c in comps), key=lambda z: iso_order.get(z, 0))
            state.effective_iso_zone = worst_iso

            tier_order = {"TIER-1: NORMAL RUN": 0, "TIER-2: WATCH": 1, "TIER-3: PLAN MAINTENANCE": 2, "TIER-4: IMMEDIATE INTERVENTION": 3}
            worst_tier = max((c.action_tier for c in comps), key=lambda t: tier_order.get(t, 0))
            state.effective_action_tier = worst_tier

            # Freshness and uncertainty evaluation
            is_fresh, staleness_sec = self.validator.check_freshness(state.latest_timestamp, reference_time)
            state.is_stale = not is_fresh
            state.is_uncertain = state.mean_confidence < 0.60

            if state.effective_defect_stage == "Severe Spalling" or state.worst_health_index < 0.40 or state.max_p_risk >= 0.85:
                state.state_status = "CRITICAL"
            elif state.worst_health_index < 0.90 or state.max_p_risk >= 0.15:
                state.state_status = "DEGRADED"
            elif state.is_stale:
                state.state_status = "STALE"
            else:
                state.state_status = "NOMINAL"

            return True

    def get_state(self, canonical_id: str, reference_time: Optional[datetime] = None) -> EquipmentHealthState:
        """Retrieves current health state. If unmonitored, returns synthetic fallback state."""
        with self._lock:
            state = self._states.get(canonical_id)
            if state is not None:
                # Refresh staleness dynamically
                is_fresh, _ = self.validator.check_freshness(state.latest_timestamp, reference_time)
                state.is_stale = not is_fresh
                if state.is_stale and state.state_status == "NOMINAL":
                    state.state_status = "STALE"
                return state

            # Fallback for unmonitored equipment
            identity = self.mapper.get_identity(canonical_id)
            category = identity.category if identity else EquipmentCategory.HAUL_TRUCK

            if self.missing_policy == MissingDataPolicy.CONSERVATIVE:
                return EquipmentHealthState(
                    canonical_id=canonical_id,
                    category=category,
                    worst_health_index=0.85,
                    max_p_risk=0.20,
                    max_severity_score=1.5,
                    effective_defect_stage="Incipient Pitting",
                    effective_iso_zone="Zone B",
                    effective_action_tier="TIER-2: WATCH",
                    mean_confidence=0.50,
                    state_status="UNMONITORED_CONSERVATIVE"
                )
            else:
                return EquipmentHealthState(
                    canonical_id=canonical_id,
                    category=category,
                    worst_health_index=1.0,
                    max_p_risk=0.05,
                    max_severity_score=0.2,
                    effective_defect_stage="Healthy",
                    effective_iso_zone="Zone A",
                    effective_action_tier="TIER-1: NORMAL RUN",
                    mean_confidence=0.50,
                    state_status="UNMONITORED"
                )

    def clear(self):
        """Clears all cached health states."""
        with self._lock:
            self._states.clear()


# =============================================================================
# 5. HEALTH-AWARE CONSTRAINT ENGINE
# =============================================================================

@dataclass
class TruckDispatchConstraint:
    canonical_id: str
    nominal_payload_tons: float
    effective_payload_tons: float
    payload_derate_pct: float
    speed_factor: float
    max_elevation_allowed_m: float
    is_grounded: bool
    route_status: str
    recommendation: str
    decision_reason: str


@dataclass
class ShovelAvailabilityConstraint:
    canonical_id: str
    mandatory_ro_availability: float  # Operational availability specified by RO
    pm_health_availability: float    # Availability permitted by PM health
    effective_availability: float     # min(RO, PM)
    capacity_derate_pct: float
    is_grounded: bool
    status: str
    recommendation: str


class HealthAwareConstraintEngine:
    """
    Translates verified equipment health states into concrete mathematical
    constraints for the LP flow solver and discrete-event simulation.
    """

    def __init__(self, state_store: PMHealthStateStore):
        self.state_store = state_store

    def compute_truck_constraint(
        self,
        truck_id: str,
        truck_model_key: str = "KOM_980E",
        reference_time: Optional[datetime] = None
    ) -> TruckDispatchConstraint:
        """
        Computes health-conditioned payload derating, speed throttling,
        and pit elevation lift limits for haul trucks.
        """
        state = self.state_store.get_state(truck_id, reference_time)
        identity = self.state_store.mapper.get_identity(truck_id)
        nominal_payload = identity.nominal_capacity if identity else 360.0

        stage = state.effective_defect_stage
        hi = state.worst_health_index
        p_risk = state.max_p_risk

        # 1. Critical Fault / Severe Spalling -> Grounded
        if stage == "Severe Spalling" or hi < 0.40 or p_risk >= 0.85:
            return TruckDispatchConstraint(
                canonical_id=truck_id,
                nominal_payload_tons=nominal_payload,
                effective_payload_tons=0.0,
                payload_derate_pct=100.0,
                speed_factor=0.0,
                max_elevation_allowed_m=0.0,
                is_grounded=True,
                route_status="GROUNDED_EMERGENCY_OVERHAUL",
                recommendation=f"CRITICAL FAULT ({stage}): Imminent powertrain failure. Grounded immediately; route to workshop.",
                decision_reason=f"Severe degradation detected (HI={hi:.2f}, P_risk={p_risk:.2f}). 100% capacity derate applied."
            )

        # 2. Moderate Pitting -> 20% derate, <=50m elevation lift
        elif stage == "Moderate Pitting" or hi < 0.70 or p_risk >= 0.40:
            effective_cap = round(nominal_payload * 0.80, 1)
            return TruckDispatchConstraint(
                canonical_id=truck_id,
                nominal_payload_tons=nominal_payload,
                effective_payload_tons=effective_cap,
                payload_derate_pct=20.0,
                speed_factor=0.85,
                max_elevation_allowed_m=50.0,
                is_grounded=False,
                route_status="RESTRICTED_FLAT_HAUL",
                recommendation="Moderate gear tooth fatigue. Restricted to shallow benches (<50m lift) with 20% payload reduction.",
                decision_reason=f"Moderate wear detected (HI={hi:.2f}). Restricted from steep pit ramps to prevent in-pit stalls."
            )

        # 3. Incipient Pitting / Stale Telemetry -> 10% derate, <=80m elevation lift
        elif stage == "Incipient Pitting" or hi < 0.90 or p_risk >= 0.15 or state.is_stale:
            effective_cap = round(nominal_payload * 0.90, 1)
            reason = "Incipient vibration anomaly" if not state.is_stale else "Telemetry stale (>30m); conservative buffer applied"
            return TruckDispatchConstraint(
                canonical_id=truck_id,
                nominal_payload_tons=nominal_payload,
                effective_payload_tons=effective_cap,
                payload_derate_pct=10.0,
                speed_factor=0.95,
                max_elevation_allowed_m=80.0,
                is_grounded=False,
                route_status="PERMITTED_DERATED",
                recommendation=f"{reason}. 10% payload derate and <80m ramp limit active.",
                decision_reason=f"Wear or staleness detected (HI={hi:.2f}, Stale={state.is_stale}). 10% derate applied."
            )

        # 4. Healthy / Nominal
        else:
            return TruckDispatchConstraint(
                canonical_id=truck_id,
                nominal_payload_tons=nominal_payload,
                effective_payload_tons=nominal_payload,
                payload_derate_pct=0.0,
                speed_factor=1.0,
                max_elevation_allowed_m=250.0,
                is_grounded=False,
                route_status="PERMITTED_ALL_ROUTES",
                recommendation="Truck in nominal mechanical condition. Standard full-payload dispatch permitted.",
                decision_reason=f"Healthy condition verified (HI={hi:.2f}, P_risk={p_risk:.2f})."
            )

    def compute_shovel_constraint(
        self,
        shovel_id: str,
        mandatory_ro_availability: float = 1.0,
        reference_time: Optional[datetime] = None
    ) -> ShovelAvailabilityConstraint:
        """
        Computes shovel availability factor A_i for the HiGHS LP flow solver.
        Strictly enforces Rule 7: PM constraints NEVER override mandatory RO availability.
        A_i^eff = min(A_i^RO, A_i^PM).
        """
        state = self.state_store.get_state(shovel_id, reference_time)
        ro_avail = float(max(0.0, min(1.0, mandatory_ro_availability)))

        stage = state.effective_defect_stage
        hi = state.worst_health_index
        p_risk = state.max_p_risk

        # Determine PM-governed availability
        if stage == "Severe Spalling" or hi < 0.40 or p_risk >= 0.85:
            pm_avail = 0.0
            status = "GROUNDED_CRITICAL"
            rec = "CRITICAL FAULT: Shovel isolated from fleet dispatch. En-route trucks reallocated."
        elif stage == "Moderate Pitting" or hi < 0.70 or p_risk >= 0.40:
            pm_avail = 0.65
            status = "DERATED_PLANNED_MAINTENANCE"
            rec = "Moderate hoist/crowd wear. Service rate derated by 35% pending maintenance window."
        elif stage == "Incipient Pitting" or hi < 0.90 or p_risk >= 0.15 or state.is_stale:
            pm_avail = 0.90
            status = "DERATED_MONITORED"
            rec = "Incipient vibration anomaly. Service rate derated by 10% to mitigate bucket impact stresses."
        else:
            pm_avail = 1.00
            status = "NOMINAL_FULL_CAPACITY"
            rec = "Shovel mechanical drive nominal. Full service capacity permitted."

        # Rule 7: PM cannot override mandatory RO stoppage (e.g. blasting, shift pause)
        effective_avail = min(ro_avail, pm_avail)
        derate_pct = round((1.0 - effective_avail) * 100.0, 1)

        return ShovelAvailabilityConstraint(
            canonical_id=shovel_id,
            mandatory_ro_availability=ro_avail,
            pm_health_availability=pm_avail,
            effective_availability=round(effective_avail, 3),
            capacity_derate_pct=derate_pct,
            is_grounded=(effective_avail == 0.0),
            status=status,
            recommendation=rec
        )


# =============================================================================
# 6. DECISION AUDIT & TRACEABILITY SCHEMA
# =============================================================================

@dataclass
class IntegrationDecisionLog:
    log_id: str = field(default_factory=lambda: f"DEC-{uuid.uuid4().hex[:8]}")
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    equipment_id: str = ""
    category: str = "HAUL_TRUCK"
    source_pm_asset: str = ""
    health_index: float = 1.0
    defect_stage: str = "Healthy"
    confidence: float = 1.0
    is_stale: bool = False
    applied_constraint: Dict[str, Any] = field(default_factory=dict)
    decision_action: str = ""
    reason: str = ""
    integration_enabled: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "log_id": self.log_id,
            "timestamp": self.timestamp.isoformat(),
            "equipment_id": self.equipment_id,
            "category": self.category,
            "source_pm_asset": self.source_pm_asset,
            "health_index": round(self.health_index, 3),
            "defect_stage": self.defect_stage,
            "confidence": round(self.confidence, 3),
            "is_stale": self.is_stale,
            "applied_constraint": self.applied_constraint,
            "decision_action": self.decision_action,
            "reason": self.reason,
            "integration_enabled": self.integration_enabled
        }


# =============================================================================
# 7. CENTRAL PM-TO-RO INTEGRATION MANAGER
# =============================================================================

class PMROIntegrationManager:
    """
    Central orchestrator providing high-level interfaces for PM ingestion,
    RO LP flow rate adaptation, OpenMines simulation integration, and decision logging.
    """

    _instance = None
    _singleton_lock = threading.Lock()

    @classmethod
    def get_instance(cls, enabled: bool = True):
        with cls._singleton_lock:
            if cls._instance is None:
                cls._instance = cls(enabled=enabled)
            return cls._instance

    def __init__(
        self,
        enabled: bool = True,
        unknown_policy: UnknownEquipmentPolicy = UnknownEquipmentPolicy.SAFE_FALLBACK,
        missing_policy: MissingDataPolicy = MissingDataPolicy.NEUTRAL_DEFAULT,
        max_staleness_seconds: float = DEFAULT_STALENESS_SECONDS
    ):
        self.enabled = enabled
        self.mapper = EquipmentMapper(unknown_policy=unknown_policy)
        self.validator = DataFreshnessValidator(max_staleness_seconds=max_staleness_seconds)
        self.state_store = PMHealthStateStore(
            mapper=self.mapper,
            freshness_validator=self.validator,
            missing_policy=missing_policy
        )
        self.constraint_engine = HealthAwareConstraintEngine(self.state_store)
        self._decision_logs: List[IntegrationDecisionLog] = []
        self._lock = threading.RLock()

    def enable(self):
        """Enables health-aware dispatch constraints."""
        with self._lock:
            self.enabled = True
            logger.info("PM-to-RO CPS Integration Layer ENABLED.")

    def disable(self):
        """Disables integration, restoring 100% legacy RO baseline behavior."""
        with self._lock:
            self.enabled = False
            logger.info("PM-to-RO CPS Integration Layer DISABLED (Legacy RO baseline active).")

    def is_enabled(self) -> bool:
        return self.enabled

    def clear(self):
        """Resets all stored equipment states and decision logs."""
        with self._lock:
            self.state_store.clear()
            self._decision_logs.clear()

    # -------------------------------------------------------------------------
    # Ingestion API
    # -------------------------------------------------------------------------
    def ingest_prediction(
        self,
        source_asset_id: str,
        health_index: float = 1.0,
        p_risk: float = 0.05,
        severity_score: float = 0.2,
        defect_stage: str = "Healthy",
        iso_zone: str = "Zone A",
        action_tier: str = "TIER-1: NORMAL RUN",
        confidence: float = 0.95,
        timestamp: Optional[datetime] = None,
        sequence_num: int = 1,
        subsystem: str = "General",
        raw_features: Optional[Dict[str, Any]] = None
    ) -> bool:
        """Constructs and ingests a validated PMPredictionPayload."""
        payload = PMPredictionPayload(
            source_asset_id=source_asset_id,
            timestamp=timestamp or datetime.now(timezone.utc),
            sequence_num=sequence_num,
            health_index=health_index,
            p_risk=p_risk,
            severity_score=severity_score,
            defect_stage=defect_stage,
            iso_zone=iso_zone,
            action_tier=action_tier,
            confidence=confidence,
            subsystem=subsystem,
            raw_features=raw_features or {}
        )
        return self.state_store.update_with_prediction(payload)

    def ingest_payload(self, payload: PMPredictionPayload) -> bool:
        return self.state_store.update_with_prediction(payload)

    # -------------------------------------------------------------------------
    # RO Constraints & Dispatch Adapters
    # -------------------------------------------------------------------------
    def get_truck_constraint(
        self,
        truck_id: str,
        truck_model_key: str = "KOM_980E",
        reference_time: Optional[datetime] = None
    ) -> TruckDispatchConstraint:
        """Retrieves active dispatch constraints for a haul truck."""
        with self._lock:
            # If disabled, return pure nominal baseline
            if not self.enabled:
                identity = self.mapper.get_identity(truck_id)
                nom_cap = identity.nominal_capacity if identity else 360.0
                return TruckDispatchConstraint(
                    canonical_id=truck_id,
                    nominal_payload_tons=nom_cap,
                    effective_payload_tons=nom_cap,
                    payload_derate_pct=0.0,
                    speed_factor=1.0,
                    max_elevation_allowed_m=250.0,
                    is_grounded=False,
                    route_status="PERMITTED_ALL_ROUTES",
                    recommendation="Integration disabled: Nominal unconstrained RO dispatch active.",
                    decision_reason="Integration toggle is OFF."
                )

            constraint = self.constraint_engine.compute_truck_constraint(
                truck_id=truck_id,
                truck_model_key=truck_model_key,
                reference_time=reference_time
            )

            # Log decision audit
            state = self.state_store.get_state(truck_id, reference_time)
            log = IntegrationDecisionLog(
                equipment_id=truck_id,
                category="HAUL_TRUCK",
                source_pm_asset=list(state.components.keys())[0] if state.components else truck_id,
                health_index=state.worst_health_index,
                defect_stage=state.effective_defect_stage,
                confidence=state.mean_confidence,
                is_stale=state.is_stale,
                applied_constraint={
                    "derate_pct": constraint.payload_derate_pct,
                    "effective_payload": constraint.effective_payload_tons,
                    "max_elevation": constraint.max_elevation_allowed_m,
                    "is_grounded": constraint.is_grounded
                },
                decision_action=constraint.route_status,
                reason=constraint.decision_reason,
                integration_enabled=True
            )
            self._decision_logs.append(log)
            return constraint

    def get_shovel_availability(
        self,
        shovel_id: str,
        mandatory_ro_availability: float = 1.0,
        reference_time: Optional[datetime] = None
    ) -> float:
        """Returns the effective availability factor A_i in [0.0, 1.0] for a loading shovel."""
        with self._lock:
            if not self.enabled:
                return float(max(0.0, min(1.0, mandatory_ro_availability)))

            c = self.constraint_engine.compute_shovel_constraint(
                shovel_id=shovel_id,
                mandatory_ro_availability=mandatory_ro_availability,
                reference_time=reference_time
            )

            state = self.state_store.get_state(shovel_id, reference_time)
            log = IntegrationDecisionLog(
                equipment_id=shovel_id,
                category="SHOVEL",
                source_pm_asset=list(state.components.keys())[0] if state.components else shovel_id,
                health_index=state.worst_health_index,
                defect_stage=state.effective_defect_stage,
                confidence=state.mean_confidence,
                is_stale=state.is_stale,
                applied_constraint={
                    "ro_avail": c.mandatory_ro_availability,
                    "pm_avail": c.pm_health_availability,
                    "effective_avail": c.effective_availability,
                    "capacity_derate_pct": c.capacity_derate_pct
                },
                decision_action=c.status,
                reason=c.recommendation,
                integration_enabled=True
            )
            self._decision_logs.append(log)
            return c.effective_availability

    def adapt_availability_vector(
        self,
        shovel_ids: List[str],
        base_availabilities: Optional[List[float]] = None,
        reference_time: Optional[datetime] = None
    ) -> List[float]:
        """
        Takes a list of shovel IDs and base RO availability vector,
        and returns the health-modulated availability vector A_i for HiGHS LP solver.
        """
        base = base_availabilities or [1.0] * len(shovel_ids)
        adapted = []
        for sid, b_val in zip(shovel_ids, base):
            eff = self.get_shovel_availability(sid, mandatory_ro_availability=b_val, reference_time=reference_time)
            adapted.append(eff)
        return adapted

    def evaluate_route_dispatch(
        self,
        truck_id: str,
        target_shovel_id: str,
        bench_elevation_m: float,
        current_queue_trucks: int = 1
    ) -> Dict[str, Any]:
        """
        Evaluates whether a truck dispatch to a specific shovel bench is permitted under health constraints.
        """
        constraint = self.get_truck_constraint(truck_id)
        shovel_avail = self.get_shovel_availability(target_shovel_id)

        if constraint.is_grounded:
            return {
                "permitted": False,
                "status": "PROHIBITED_GROUNDED",
                "recommended_action": "DIVERT_TO_MAINTENANCE_BAY",
                "reason": constraint.decision_reason
            }

        if shovel_avail == 0.0:
            return {
                "permitted": False,
                "status": "PROHIBITED_SHOVEL_UNAVAILABLE",
                "recommended_action": "REROUTE_TO_ACTIVE_BENCH",
                "reason": f"Shovel {target_shovel_id} is unavailable (A_i = 0.0)."
            }

        if bench_elevation_m > constraint.max_elevation_allowed_m:
            return {
                "permitted": False,
                "status": "PROHIBITED_RAMP_GRADIENT_EXCEEDED",
                "recommended_action": "REROUTE_TO_SHALLOW_BENCH",
                "reason": f"Bench lift ({bench_elevation_m:.0f}m) exceeds health ceiling ({constraint.max_elevation_allowed_m:.0f}m)."
            }

        return {
            "permitted": True,
            "status": "APPROVED",
            "effective_payload_tons": constraint.effective_payload_tons,
            "speed_factor": constraint.speed_factor,
            "reason": constraint.decision_reason
        }

    def get_decision_logs(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock:
            return [l.to_dict() for l in self._decision_logs[-limit:]]
