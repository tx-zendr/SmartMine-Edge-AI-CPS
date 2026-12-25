"""
Integration Tests for SmartMine Edge AI-CPS Web Portals
=======================================================
Verifies FastAPI endpoints for:
1. pmweb: Rock Drill, Vibration CBM, CFG-42 Centrifuge
2. rsrunweb: Empirical Telemetry Cleaner, HiGHS LP Balancer, OpenMines DES Simulator
3. unified: Master Cyber-Physical System Dashboard
"""

import pytest
from starlette.testclient import TestClient
from fastapi_edge.pmweb.app import app as pm_app
from fastapi_edge.rsrunweb.app import app as ro_app
from fastapi_edge.unified.app import unified_app


@pytest.fixture(scope="module")
def pm_client():
    return TestClient(pm_app)


@pytest.fixture(scope="module")
def ro_client():
    return TestClient(ro_app)


@pytest.fixture(scope="module")
def unified_client():
    return TestClient(unified_app)


def test_pmweb_index_and_presets(pm_client):
    """Verifies that pmweb serves HTML and presets correctly."""
    r_index = pm_client.get("/")
    assert r_index.status_code == 200
    assert "SmartMine Edge AI-CPS" in r_index.text

    r_presets = pm_client.get("/api/presets")
    assert r_presets.status_code == 200
    data = r_presets.json()
    assert "rock_drill" in data
    assert "vibration" in data
    assert "cfg42" in data


def test_pmweb_rock_drill_inference(pm_client):
    """Verifies rock drill prediction endpoint."""
    r_presets = pm_client.get("/api/presets")
    rd_p = r_presets.json()["rock_drill"]
    preset = rd_p.get("healthy_baseline") or rd_p.get("healthy_preset")

    payload = {
        "features": preset,
        "cycle_id": "TEST_CYCLE_01",
        "rig_id": "Rig_Test_01"
    }
    r = pm_client.post("/api/rock-drill/predict", json=payload)
    assert r.status_code == 200
    res = r.json()
    assert "classifier_inference" in res
    assert res["classifier_inference"]["predicted_class_id"] in range(1, 12)
    assert "condition_alert" in res


def test_pmweb_vibration_inference(pm_client):
    """Verifies vibration CBM inference endpoint."""
    r_presets = pm_client.get("/api/presets")
    vb_p = r_presets.json()["vibration"]
    preset = vb_p.get("healthy_nominal") or vb_p.get("healthy_preset")

    payload = {"features": preset}
    r = pm_client.post("/api/vibration/predict", json=payload)
    assert r.status_code == 200
    res = r.json()
    assert "p_risk" in res
    assert 0.0 <= res["p_risk"] <= 1.0
    assert "t_cbm_maintenance_hours" in res
    assert "action_tier" in res


def test_pmweb_cfg42_inference(pm_client):
    """Verifies CFG-42 centrifuge streaming condition monitoring endpoint."""
    payload = {
        "Torque": 62.5,
        "Vibration": 3.1,
        "Bearing_Temp_SolidEnd": 48.2,
        "Bearing_Temp_LiquidEnd": 45.1
    }
    r = pm_client.post("/api/cfg42/predict", json=payload)
    assert r.status_code == 200
    res = r.json()
    assert "regime" in res
    assert "health_index" in res
    assert "condition_state" in res


def test_rsrunweb_index_and_cleaning(ro_client):
    """Verifies rsrunweb index and empirical cleaning rules."""
    r_index = ro_client.get("/")
    assert r_index.status_code == 200
    assert "OpenMines" in r_index.text

    # Valid cycle
    r_valid = ro_client.post("/api/clean-record", json={"model": "CAT 797F", "payload_tonnes": 400.0})
    assert r_valid.status_code == 200
    assert r_valid.json()["is_valid_cycle"] is True

    # 65534t Overflow anomaly
    r_over = ro_client.post("/api/clean-record", json={"model": "KOM 930E-4SE", "payload_tonnes": 65534.0})
    assert r_over.status_code == 200
    assert r_over.json()["is_valid_cycle"] is False
    assert "OVERFLOW" in r_over.json()["status"]


def test_rsrunweb_lp_optimization(ro_client):
    """Verifies SciPy HiGHS LP flow balancing endpoint."""
    payload = {
        "num_trucks": 18,
        "availability_vector": [1.0, 1.0, 1.0],
        "shovel_capacities": [2400.0, 2200.0, 2000.0]
    }
    r = ro_client.post("/api/lp-optimize", json=payload)
    assert r.status_code == 200
    res = r.json()
    assert res["success"] is True
    assert len(res["optimal_trip_rates_per_hr"]) == 3
    assert res["projected_hourly_tonnage"] > 0


@pytest.mark.requires_openmines
def test_rsrunweb_simulation_execution(ro_client):
    """Verifies real OpenMines 0.2.0 simulation execution endpoint."""
    payload = {
        "sim_time_minutes": 30,
        "policy": "LP_Guided_Flow_Balancing",
        "truck_counts": {"CAT 797F": 2, "KOM 930E-4SE": 3, "KOM 980E": 2}
    }
    r = ro_client.post("/api/run-simulation", json=payload)
    assert r.status_code == 200
    res = r.json()
    assert res["status"] == "success"
    assert res["produced_tons"] >= 0.0
    assert "avg_queue_delay_per_cycle" in res


def test_unified_portal_routing(unified_client):
    """Verifies that unified master portal loads and mounts both subsystems."""
    r = unified_client.get("/")
    assert r.status_code == 200
    assert "SmartMine Edge AI-CPS" in r.text
    assert "/pm/" in r.text
    assert "/ro/" in r.text
