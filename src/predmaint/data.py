"""Load the raw data and check it before anything is trained or scored."""

from pathlib import Path

import pandas as pd

COLUMN_NAMES = {
    "UDI": "udi",
    "Product ID": "product_id",
    "Type": "type",
    "Air temperature [K]": "air_temp_k",
    "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
    "Machine failure": "failure",
}

TARGET = "failure"
SENSOR_COLUMNS = ["air_temp_k", "process_temp_k", "speed_rpm", "torque_nm", "tool_wear_min"]
INPUT_COLUMNS = ["type", *SENSOR_COLUMNS]

# These say *how* a machine failed, so they are only known after the failure.
# Using them as inputs would leak the answer to the model.
LEAKAGE_COLUMNS = ["TWF", "HDF", "PWF", "OSF", "RNF"]

PRODUCT_TYPES = {"L", "M", "H"}

# Wide physical limits: they catch unit mistakes (Celsius sent as Kelvin) and
# broken sensors, not merely unusual readings.
VALID_RANGES = {
    "air_temp_k": (250, 350),
    "process_temp_k": (250, 400),
    "speed_rpm": (0, 5000),
    "torque_nm": (0, 200),
    "tool_wear_min": (0, 500),
}


class DataValidationError(ValueError):
    """Raised with every problem found, not just the first one."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("Data validation failed:\n- " + "\n- ".join(problems))


def load_raw(path: str | Path) -> pd.DataFrame:
    # utf-8-sig removes the invisible BOM character at the start of the UCI file.
    return pd.read_csv(path, encoding="utf-8-sig").rename(columns=COLUMN_NAMES)


def find_problems(df: pd.DataFrame, require_target: bool = True) -> list[str]:
    """Return a readable message for each problem; an empty list means valid."""
    required = INPUT_COLUMNS + ([TARGET] if require_target else [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        return [f"missing columns: {missing}"]
    if df.empty:
        return ["no rows"]

    problems = []
    for col in required:
        if n := int(df[col].isna().sum()):
            problems.append(f"{col}: {n} missing values")

    unknown = set(df["type"].dropna().unique()) - PRODUCT_TYPES
    if unknown:
        problems.append(f"type: unknown values {sorted(map(str, unknown))}")

    for col, (low, high) in VALID_RANGES.items():
        if not pd.api.types.is_numeric_dtype(df[col]):
            problems.append(f"{col}: not numeric")
            continue
        values = df[col].dropna()
        if n := int((~values.between(low, high)).sum()):
            problems.append(f"{col}: {n} values outside [{low}, {high}]")

    if require_target and not set(df[TARGET].dropna().unique()) <= {0, 1}:
        problems.append(f"{TARGET}: values other than 0 and 1")
    if "udi" in df.columns and (n := int(df["udi"].duplicated().sum())):
        problems.append(f"udi: {n} duplicate ids")
    return problems


def validate(df: pd.DataFrame, require_target: bool = True) -> None:
    if problems := find_problems(df, require_target):
        raise DataValidationError(problems)
