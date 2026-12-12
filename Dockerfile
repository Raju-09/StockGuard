# Multi-stage Dockerfile for StockGuard Production Serving (Render & Docker compatible)
FROM python:3.11-slim AS base

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000

WORKDIR /app

# Install minimal system dependencies for healthchecks
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy package metadata and core source, then install runtime dependencies
COPY pyproject.toml requirements.txt README.md ./
COPY src/ ./src/

RUN pip install --upgrade pip setuptools wheel && \
    pip install -e .

# Copy application, training script, models, and data directories
COPY app/ ./app/
COPY scripts/ ./scripts/
COPY models/ ./models/
COPY data/ ./data/

# Generate simulated dataset and train models during build if not present
# (data/raw/*.csv and models/*.joblib are gitignored for clean repositories)
RUN if [ ! -f data/raw/observed_daily.csv ]; then python src/simulate.py; fi && \
    if ! ls models/*.joblib >/dev/null 2>&1; then python scripts/train_all.py; fi

EXPOSE 8000

# Healthcheck honors dynamic $PORT injected by PaaS platforms like Render
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:${PORT:-8000}/health || exit 1

# Start production uvicorn server on dynamic $PORT (defaults to 8000 locally)
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
