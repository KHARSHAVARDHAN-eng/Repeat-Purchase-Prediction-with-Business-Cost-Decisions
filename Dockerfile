FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1 \
    MLFLOW_DISABLE_AGENT_HINT=1

WORKDIR /app

# libgomp1 is required by LightGBM and XGBoost on Linux
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

COPY pyproject.toml uv.lock README.md ./
COPY src/ ./src/
COPY app/ ./app/
COPY scripts/ ./scripts/

ARG INSTALL_UI=false
RUN if [ "$INSTALL_UI" = "true" ]; then \
      uv pip install --no-cache ".[ui]"; \
    else \
      uv pip install --no-cache .; \
    fi

RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/artifacts /app/data \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
