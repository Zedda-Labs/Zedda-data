FROM python:3.12.16-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch & Torchvision first
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch==2.15.0+cpu torchvision==0.29.2+cpu

COPY core-engine/requirements.lock ./requirements.lock
RUN pip install --no-cache-dir -r requirements.lock

COPY core-engine /app/core-engine
COPY ml-worker /app/ml-worker

ENV PYTHONPATH=/app/core-engine:/app/ml-worker
WORKDIR /app/ml-worker

CMD ["python", "worker.py"]

