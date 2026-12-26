# AutoSage ML Worker — Multi-Stage Non-Root Production Image (INFRA-06)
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

COPY core-engine/requirements.txt ./core-engine/requirements.txt
COPY core-engine/requirements.lock ./core-engine/requirements.lock
COPY ml-worker/requirements.txt ./ml-worker/requirements.txt
RUN pip install --no-cache-dir -r ml-worker/requirements.txt -c core-engine/requirements.lock

FROM python:3.12-slim AS runtime

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 1001 autosage \
    && useradd --system --uid 1001 --gid autosage --create-home autosage

COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/home/autosage \
    PYTHONPATH=/app/core-engine:/app/ml-worker

COPY --chown=autosage:autosage core-engine /app/core-engine
COPY --chown=autosage:autosage ml-worker /app/ml-worker

RUN mkdir -p /app/data /app/storage_data /tmp && \
    chown -R autosage:autosage /app /app/data /app/storage_data /tmp

USER autosage
WORKDIR /app/ml-worker

CMD ["python", "worker.py"]
