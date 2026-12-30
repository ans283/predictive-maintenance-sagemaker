# Serves the trained model. Train first: artifacts/model must exist.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_DIR=/app/model

WORKDIR /app

# The lock file keeps scikit-learn identical to the version that trained the model.
# Only the API packages are installed; MLflow, XGBoost and plotting are not needed here.
# (If XGBoost is ever the selected model, add it to the "api" extra.)
COPY pyproject.toml requirements-lock.txt ./
COPY src ./src
RUN pip install ".[api]" -c requirements-lock.txt

COPY artifacts/model ./model

# Don't run as root.
RUN useradd --no-create-home --uid 10001 appuser
USER appuser

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://localhost:8080/health', timeout=4)"]

CMD ["uvicorn", "predmaint.api:app", "--host", "0.0.0.0", "--port", "8080", "--no-access-log"]
