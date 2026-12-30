import numpy as np
import pandas as pd
import pytest

from predmaint.data import LEAKAGE_COLUMNS
from predmaint.features import FeatureBuilder

ROW = pd.DataFrame(
    {
        "type": ["M"],
        "air_temp_k": [300.0],
        "process_temp_k": [310.0],
        "speed_rpm": [1500],
        "torque_nm": [40.0],
        "tool_wear_min": [100],
    }
)


def test_engineered_values_match_hand_calculation():
    out = FeatureBuilder().fit_transform(ROW).iloc[0]
    assert out["type_rank"] == 1
    assert out["temp_diff_k"] == pytest.approx(10)
    assert out["power_w"] == pytest.approx(40 * 1500 * 2 * np.pi / 60)
    assert out["strain"] == pytest.approx(4000)


def test_leakage_and_id_columns_never_reach_the_model():
    leaky = ROW.assign(udi=1, failure=1, **dict.fromkeys(LEAKAGE_COLUMNS, 1))
    assert set(FeatureBuilder().fit_transform(leaky)).isdisjoint(
        {"udi", "failure", *LEAKAGE_COLUMNS}
    )


@pytest.mark.parametrize("engineered", [True, False])
def test_feature_names_match_output(engineered):
    builder = FeatureBuilder(engineered=engineered)
    assert list(builder.fit_transform(ROW)) == list(builder.get_feature_names_out())


def test_unknown_type_fails_and_input_is_not_changed():
    before = ROW.copy()
    FeatureBuilder().fit_transform(ROW)
    pd.testing.assert_frame_equal(ROW, before)
    with pytest.raises(ValueError, match="unknown product type"):
        FeatureBuilder().fit_transform(ROW.assign(type="X"))
