# Predictive Maintenance: Machine Failure Risk

[![CI](https://github.com/ans283/predictive-maintenance-sagemaker/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ans283/predictive-maintenance-sagemaker/actions/workflows/ci.yml)

Predicts whether a machine reading indicates a failure, using the
[AI4I 2020 dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
(10,000 readings, 339 failures).

**Status:** the ML pipeline, prediction API, Docker image and CI are working. AWS SageMaker
deployment is planned.

## Results

Measured on 2,000 test readings (68 failures) that were not used for training,
model choice or threshold choice.

| Measure | Result |
|---|---|
| PR-AUC | **0.904** (95% interval 0.838 to 0.960; random guessing: 0.034) |
| Recall | **84%** (57 of 68 failures caught) |
| Precision | **95%** (3 false alarms in 60 alerts) |

Accuracy is not reported: always answering "no failure" would score 96.6%.

![Precision and recall](docs/precision_recall.png)

### Model comparison

5-fold cross-validated PR-AUC on the training data:

| Model | PR-AUC |
|---|---|
| Dummy baseline | 0.034 |
| Logistic regression | 0.502 |
| XGBoost | 0.879 |
| **Random forest (selected)** | **0.912** |

### Do the engineered features help?

Yes, mostly by removing false alarms:

| Random forest | Test PR-AUC | Recall | Precision | False alarms |
|---|---|---|---|---|
| Raw sensors only | 0.838 | 84% | 55% | 47 |
| With engineered features | 0.904 | 84% | 95% | 3 |

- `temp_diff_k`: process minus air temperature (cooling)
- `power_w`: torque x angular speed
- `strain`: torque x tool wear

## Known limits

- **Tool-wear failures are mostly missed.** The model caught all 58 heat, power and overstrain
  failures in the test set, but only 1 of 10 tool-wear failures.
- **A time-ordered test is harder.** Training on the first 80% of rows and testing on the last 20%
  gives PR-AUC 0.820, recall 74% and precision 62%. That is just below this project's 75% recall
  gate. The test period also has fewer failures (39).
- **The data is synthetic.** Its failures follow documented rules about temperature, power and
  strain, which the engineered features resemble. Real machines would be harder.
- **It classifies the current reading.** The data has no real timestamps, so the model does not say
  how long until a failure.
- **The alert threshold rests on an assumption** that a missed failure costs 10 times a false alarm.
  Change it in `configs/config.yaml`.
- **High risk scores run low.** Predicted risks above about 0.4 understate the real failure rate
  ([chart](docs/calibration.png)), so treat them as a ranking, not exact probabilities.

## How it works

| Step | Command | What it does |
|---|---|---|
| 1 | `python -m predmaint.prepare` | Downloads, checks and splits the data |
| 2 | `python -m predmaint.train` | Tunes and compares models, sets the alert threshold |
| 3 | `python -m predmaint.evaluate` | Scores the test set and applies the quality gate |
| - | `python -m predmaint.predict in.csv out.csv` | Scores new readings |

## Prediction API

Train the model first (steps 1 and 2), then build and run the container:

```powershell
docker build -t predmaint-api .
docker run --rm -p 127.0.0.1:8080:8080 predmaint-api
```

Open <http://127.0.0.1:8080/docs> to try it in the browser. (On Windows, `localhost` can add about
2 seconds to each scripted request.) To run it without Docker, use
`uvicorn predmaint.api:app --port 8080`.

| Endpoint | Purpose |
|---|---|
| `POST /predict` | Failure risk and alert for 1 to 1,000 readings |
| `GET /model` | Which model is loaded, and its alert threshold |
| `GET /health` | Used by Docker to check the service is running |

Example request:

```json
{"readings": [{"type": "L", "air_temp_k": 298.9, "process_temp_k": 309.0,
               "speed_rpm": 1410, "torque_nm": 65.7, "tool_wear_min": 191}]}
```

Response:

```json
{"threshold": 0.3005, "predictions": [{"failure_probability": 0.9933, "alert": true}]}
```

Readings outside physical limits, unknown fields and missing values return a 422 error that names
the problem. Each request is logged as one line of JSON with an id, status and duration. The
container runs as a non-root user. The API has no login, so don't expose it publicly as it is.

## Continuous integration

Every push runs [this workflow](.github/workflows/ci.yml) on GitHub Actions:

1. Check code style with Ruff and run the tests.
2. Train a quick model, build the Docker image, start it and check its predictions.

The quick model only proves that the image works. The results above come from the full training run.

## Design choices

- **No leakage.** The `TWF`, `HDF`, `PWF`, `OSF` and `RNF` columns are only known after a failure,
  so they are dropped. The feature code also selects its inputs by name.
- **Same features in training and serving.** The feature code is saved inside the model.
- **No resampling.** Class balance is handled by the alert threshold, so the test set keeps its
  real failure rate.
- **Bad input is rejected**, for example a temperature sent in Celsius instead of Kelvin.

## Setup (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
```

`requirements-lock.txt` lists the exact package versions used. Training takes about 3 to 4 minutes
on a 4-core laptop. To compare runs, start `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

To reproduce the two extra experiments:

```powershell
python -m predmaint.train --raw-features-only --label raw-features --model-dir artifacts/raw_only/model
python -m predmaint.evaluate --model-dir artifacts/raw_only/model --output-dir artifacts/raw_only/evaluation

python -m predmaint.prepare --split chronological --output-dir data/chronological
python -m predmaint.train --train-path data/chronological/train.csv --label chronological --model-dir artifacts/chronological/model
python -m predmaint.evaluate --test-path data/chronological/test.csv --model-dir artifacts/chronological/model --output-dir artifacts/chronological/evaluation
```

## Data credit

AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository (2020),
[doi:10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C), licensed under CC BY 4.0.
