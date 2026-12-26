# AutoSage Core Engine — Multi-Stage Non-Root Production Image (INFRA-06)
FROM python:3.12-slim AS builder

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch==2.15.0 torchvision==0.29.2

COPY requirements.txt requirements.lock ./
RUN pip install --no-cache-dir -r requirements.txt -c requirements.lock

FROM python:3.12-slim AS runtime

WORKDIR /app

# Runtime native libs only (OpenMP for LightGBM/XGBoost/Torch/Polars, libstdc++ for DuckDB/PyArrow, curl for healthcheck)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libstdc++6 \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 1001 autosage \
    && useradd --system --uid 1001 --gid autosage --create-home autosage

COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/home/autosage

COPY --chown=autosage:autosage . .

RUN mkdir -p /app/data /app/storage_data /tmp && \
    chown -R autosage:autosage /app /app/data /app/storage_data /tmp

USER autosage

EXPOSE 8000

CMD ["sh", "-c", "alembic upgrade head && uvicorn main:app --host 0.0.0.0 --port 8000"]
