import pytest
from src.pm.core.rock_drill_pipeline import RockDrillPipeline
from src.pm.core.vibration_cbm_pipeline import VibrationCBMPipeline
from src.pm.core.cfg42_pipeline import CFG42Pipeline
import numpy as np
import pandas as pd

pytestmark = pytest.mark.smoke


@pytest.mark.parametrize("ctor",[RockDrillPipeline,VibrationCBMPipeline])
def test_incomplete_features(ctor):
    model=ctor()
    row=dict.fromkeys(model.feature_names,1.)
    row.pop(model.feature_names[-1])
    with pytest.raises(ValueError):
        model.transform(row)
    with pytest.raises(ValueError):
        model.transform(pd.DataFrame([row]))


def test_missing_severity():
    from unittest.mock import Mock
    classifier=Mock()
    classifier.predict_proba.return_value=np.array([[.1,.9]])
    p=VibrationCBMPipeline(risk_classifier=classifier)
    with pytest.raises(RuntimeError,match="Severity"):
        p.predict(dict.fromkeys(p.feature_names,1.))


def test_cfg_requires_finite_readings():
    with pytest.raises(ValueError):
        CFG42Pipeline().predict(dict(Torque=45,Vibration=np.inf,Bearing_Temp_SolidEnd=60,Bearing_Temp_LiquidEnd=62))


def test_no_invented_tachometer():
    with pytest.raises(ValueError):
        VibrationCBMPipeline().transform(dict(ax=np.ones(2048),ay=np.ones(2048),az=np.ones(2048),
                                               speed_rpm=100,load_N=50))
