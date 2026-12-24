
FROM python:3.12-slim

# Prevent Python from creating unnecessary cache files.
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV API_HOST=0.0.0.0
ENV API_PORT=8000
ENV MODEL_PATH=/app/models/linear_svc_pipeline.joblib
ENV MAX_TEXT_LENGTH=5000
ENV LOG_LEVEL=INFO

WORKDIR /app

# Install dependencies first for better Docker layer caching.
COPY api/requirements.txt ./requirements.txt

RUN pip install --no-cache-dir -r requirements.txt

# Copy application source code.
COPY api/app ./api/app

# Copy the trained model artifact.
COPY models/linear_svc_pipeline.joblib ./models/linear_svc_pipeline.joblib

# Create a non-root user.
RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

# Start the API server.
CMD uvicorn api.app.main:app --host "${API_HOST}" --port "${API_PORT}"
