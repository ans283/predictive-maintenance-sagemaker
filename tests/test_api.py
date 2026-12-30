import json

import joblib
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from predmaint.api import MAX_READINGS, create_app
from predmaint.features import FeatureBuilder
from predmaint.predict import Predictor

READING = {
    "type": "L",
    "air_temp_k": 298.9,
    "process_temp_k": 309.0,
    "speed_rpm": 1410,
    "torque_nm": 65.7,
    "tool_wear_min": 191,
}
SAFE = {**READING, "torque_nm": 20, "tool_wear_min": 5}


@pytest.fixture
def model_dir(readings, tmp_path):
    model = make_pipeline(FeatureBuilder(), StandardScaler(), LogisticRegression())
    model.fit(readings, readings["failure"])
    joblib.dump(model, tmp_path / "model.joblib")
    metadata = {"model_name": "test_model", "threshold": 0.3, "training_rows": len(readings)}
    (tmp_path / "metadata.json").write_text(json.dumps(metadata), "utf-8")
    return tmp_path


@pytest.fixture
def client(model_dir):
    with TestClient(create_app(str(model_dir))) as client:
        yield client


def test_health_and_model_info(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/model").json() == {
        "name": "test_model",
        "threshold": 0.3,
        "training_rows": 300,
    }


def test_predictions_match_the_model_and_keep_their_order(client, model_dir, readings):
    batch = readings.drop(columns=["udi", "failure"]).head(20)
    response = client.post("/predict", json={"readings": batch.to_dict(orient="records")})
    assert response.status_code == 200
    expected = Predictor(model_dir).predict(batch)
    got = response.json()["predictions"]
    assert [p["failure_probability"] for p in got] == pytest.approx(
        expected["failure_probability"].tolist()
    )
    assert [p["alert"] for p in got] == expected["alert"].tolist()


def test_risky_reading_alerts_and_safe_one_does_not(client):
    body = client.post("/predict", json={"readings": [READING, SAFE]}).json()
    assert [p["alert"] for p in body["predictions"]] == [True, False]


@pytest.mark.parametrize(
    "payload",
    [
        [{**READING, "air_temp_k": 25}],  # Celsius sent as Kelvin
        [{**READING, "type": "X"}],
        [{**READING, "torque": 5}],  # misspelled field
        [{k: v for k, v in READING.items() if k != "torque_nm"}],
        [{**READING, "speed_rpm": None}],
        [],
        [READING] * (MAX_READINGS + 1),
    ],
    ids=["celsius", "type", "extra", "missing", "null", "empty", "too-many"],
)
def test_bad_requests_are_rejected(client, payload):
    assert client.post("/predict", json={"readings": payload}).status_code == 422


def test_internal_errors_do_not_leak_details(client, monkeypatch):
    def broken(df):
        raise RuntimeError("private detail")

    monkeypatch.setattr(client.app.state.predictor, "predict", broken)
    response = client.post("/predict", json={"readings": [READING]})
    assert response.status_code == 500
    assert response.json() == {"detail": "Internal error"}
    assert response.headers["X-Request-ID"]


def test_startup_fails_without_a_model(tmp_path):
    with pytest.raises(FileNotFoundError), TestClient(create_app(str(tmp_path))):
        pass
