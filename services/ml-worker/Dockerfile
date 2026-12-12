FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch & Torchvision first
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch>=2.2.0 torchvision>=0.17.0

COPY core-engine/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY core-engine /app/core-engine
COPY ml-worker /app/ml-worker

ENV PYTHONPATH=/app/core-engine:/app/ml-worker
WORKDIR /app/ml-worker

CMD ["python", "worker.py"]

