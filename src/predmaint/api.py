"""HTTP API that returns the failure risk of machine readings.

Run: uvicorn predmaint.api:app --port 8080
Interactive docs: http://localhost:8080/docs
"""

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Annotated, Literal

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from predmaint.data import VALID_RANGES
from predmaint.predict import Predictor

MAX_READINGS = 1000

logger = logging.getLogger("predmaint.api")


def _sensor(column: str, description: str):
    """Use the same limits as the training data checks, so they can't drift apart."""
    low, high = VALID_RANGES[column]
    return Field(ge=low, le=high, allow_inf_nan=False, description=description)


class Reading(BaseModel):
    # Reject unknown fields, so a misspelled name is an error instead of being ignored.
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "type": "L",
                "air_temp_k": 298.9,
                "process_temp_k": 309.0,
                "speed_rpm": 1410,
                "torque_nm": 65.7,
                "tool_wear_min": 191,
            }
        },
    )

    type: Literal["L", "M", "H"] = Field(description="Product quality: low, medium or high")
    air_temp_k: float = _sensor("air_temp_k", "Air temperature in Kelvin")
    process_temp_k: float = _sensor("process_temp_k", "Process temperature in Kelvin")
    speed_rpm: float = _sensor("speed_rpm", "Rotational speed in rpm")
    torque_nm: float = _sensor("torque_nm", "Torque in Nm")
    tool_wear_min: float = _sensor("tool_wear_min", "Tool wear in minutes")


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    readings: Annotated[list[Reading], Field(min_length=1, max_length=MAX_READINGS)]


class Prediction(BaseModel):
    failure_probability: float
    alert: bool


class PredictResponse(BaseModel):
    threshold: float
    predictions: list[Prediction]


class ModelInfo(BaseModel):
    name: str
    threshold: float
    training_rows: int


def configure_logging() -> None:
    """Write one JSON object per line, which CloudWatch can search later."""
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.handlers = [handler]
    logger.setLevel(logging.INFO)
    logger.propagate = False


def create_app(model_dir: str | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_logging()
        # Load once at startup. A missing or broken model stops the service here,
        # rather than failing on the first request.
        app.state.predictor = Predictor(model_dir or os.getenv("MODEL_DIR", "artifacts/model"))
        yield

    app = FastAPI(title="Machine failure risk API", version="0.1.0", lifespan=lifespan)

    @app.middleware("http")
    async def log_request(request: Request, call_next):
        request_id = uuid.uuid4().hex
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            # Full details go to the log; the caller only gets an id to quote.
            logger.exception(json.dumps({"event": "error", "request_id": request_id}))
            response = JSONResponse({"detail": "Internal error"}, status_code=500)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            json.dumps(
                {
                    "event": "request",
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status": response.status_code,
                    "duration_ms": round((time.perf_counter() - start) * 1000, 1),
                }
            )
        )
        return response

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/model")
    def model_info(request: Request) -> ModelInfo:
        metadata = request.app.state.predictor.metadata
        return ModelInfo(
            name=metadata["model_name"],
            threshold=metadata["threshold"],
            training_rows=metadata["training_rows"],
        )

    # A plain "def" runs in a worker thread, so a slow prediction can't block /health.
    @app.post("/predict")
    def predict(body: PredictRequest, request: Request) -> PredictResponse:
        predictor = request.app.state.predictor
        result = predictor.predict(pd.DataFrame([r.model_dump() for r in body.readings]))
        return PredictResponse(
            threshold=predictor.threshold,
            predictions=result.to_dict(orient="records"),
        )

    return app


app = create_app()
