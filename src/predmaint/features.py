"""Turn raw sensor readings into model features.

This is a scikit-learn transformer, so it is saved inside the model file.
Training and serving therefore always run exactly the same feature code.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from predmaint.data import INPUT_COLUMNS, SENSOR_COLUMNS

TYPE_RANK = {"L": 0, "M": 1, "H": 2}  # product quality: low < medium < high
ENGINEERED = ["temp_diff_k", "power_w", "strain"]


class FeatureBuilder(TransformerMixin, BaseEstimator):
    """Add physics-based features and encode the product type.

    temp_diff_k  process minus air temperature; a small gap means poor cooling
    power_w      torque x angular speed; too low or too high is a problem
    strain       torque x tool wear; a worn tool under heavy load
    """

    def __init__(self, engineered: bool = True):
        self.engineered = engineered

    def fit(self, X: pd.DataFrame, y=None):
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        # Selecting columns by name keeps ids and leakage columns out.
        X = X[INPUT_COLUMNS]
        type_rank = X["type"].map(TYPE_RANK)
        if type_rank.isna().any():
            raise ValueError(f"unknown product type; expected one of {list(TYPE_RANK)}")

        out = X[SENSOR_COLUMNS].astype(float)
        out.insert(0, "type_rank", type_rank.astype(float))
        if self.engineered:
            out["temp_diff_k"] = out["process_temp_k"] - out["air_temp_k"]
            out["power_w"] = out["torque_nm"] * out["speed_rpm"] * 2 * np.pi / 60
            out["strain"] = out["torque_nm"] * out["tool_wear_min"]
        return out

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        names = ["type_rank", *SENSOR_COLUMNS] + (ENGINEERED if self.engineered else [])
        return np.array(names, dtype=object)
