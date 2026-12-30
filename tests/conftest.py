import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def readings() -> pd.DataFrame:
    """Small made-up dataset, so tests need no download."""
    rng = np.random.default_rng(0)
    n = 300
    air = rng.normal(300, 2, n)
    df = pd.DataFrame(
        {
            "udi": range(1, n + 1),
            "type": rng.choice(["L", "M", "H"], n),
            "air_temp_k": air,
            "process_temp_k": air + rng.normal(10, 1, n),
            "speed_rpm": rng.integers(1200, 2800, n),
            "torque_nm": rng.uniform(5, 75, n),
            "tool_wear_min": rng.integers(0, 250, n),
        }
    )
    df["failure"] = (df["torque_nm"] * df["tool_wear_min"] > 11000).astype(int)
    return df
