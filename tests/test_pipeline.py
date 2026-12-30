"""End-to-end checks with small, fast settings."""

import json

import joblib
import mlflow
import pandas as pd
import pytest

from predmaint.data import DataValidationError
from predmaint.predict import Predictor
from predmaint.prepare import split
from predmaint.train import train

CONFIG = {
    "random_state": 0,
    "training": {"cv_folds": 2, "search_iterations": 1, "n_jobs": 1},
    "costs": {"missed_failure": 10, "false_alarm": 1},
}


def test_stratified_split_keeps_failure_rate_and_loses_no_rows(readings):
    a, b = split(readings, 0.2, 0)
    assert a["failure"].mean() == pytest.approx(b["failure"].mean(), abs=0.02)
    assert sorted([*a["udi"], *b["udi"]]) == list(readings["udi"])


def test_chronological_split_tests_on_the_latest_rows(readings):
    a, b = split(readings.sample(frac=1, random_state=0), 0.2, 0, "chronological")
    assert a["udi"].max() < b["udi"].min()


def test_train_save_load_predict(readings, tmp_path):
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("test")
    model, metadata = train(readings, CONFIG)
    assert metadata["model_name"] != "dummy"

    joblib.dump(model, tmp_path / "model.joblib")
    (tmp_path / "metadata.json").write_text(json.dumps(metadata, default=float), "utf-8")
    predictor = Predictor(tmp_path)

    new = readings.drop(columns=["failure", "udi"])
    result = predictor.predict(new)
    assert result["failure_probability"].between(0, 1).all()
    assert (result["alert"] == (result["failure_probability"] >= metadata["threshold"])).all()
    # Scoring one row must match scoring it inside a batch.
    single = predictor.predict(new.iloc[[5]])
    pd.testing.assert_frame_equal(single, result.iloc[[5]])

    with pytest.raises(DataValidationError):
        predictor.predict(new.assign(air_temp_k=25.0))
