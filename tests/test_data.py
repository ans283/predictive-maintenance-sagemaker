import numpy as np
import pytest

from predmaint.data import DataValidationError, find_problems, load_raw, validate


def test_valid_data_passes(readings):
    assert find_problems(readings) == []


def test_target_is_optional_when_scoring(readings):
    unlabelled = readings.drop(columns="failure")
    assert find_problems(unlabelled, require_target=False) == []
    assert "missing columns" in find_problems(unlabelled)[0]


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("air_temp_k", 25.0, "outside"),  # Celsius sent as Kelvin
        ("torque_nm", np.nan, "missing values"),
        ("type", "X", "unknown values"),
        ("failure", 2, "other than 0 and 1"),
        ("udi", 2, "duplicate"),
    ],
)
def test_bad_values_are_reported(readings, column, value, message):
    readings.loc[0, column] = value
    problems = find_problems(readings)
    assert len(problems) == 1
    assert column in problems[0] and message in problems[0]


def test_non_numeric_and_empty_data(readings):
    assert find_problems(readings.iloc[:0]) == ["no rows"]
    readings["speed_rpm"] = "fast"
    assert "speed_rpm: not numeric" in find_problems(readings)


def test_all_problems_are_raised_together(readings):
    readings.loc[0, "type"] = "X"
    readings.loc[0, "speed_rpm"] = -5
    with pytest.raises(DataValidationError) as error:
        validate(readings)
    assert len(error.value.problems) == 2


def test_load_raw_handles_bom_and_renames(tmp_path):
    path = tmp_path / "raw.csv"
    path.write_text("UDI,Torque [Nm]\n1,42.8\n", encoding="utf-8-sig")
    assert list(load_raw(path).columns) == ["udi", "torque_nm"]
