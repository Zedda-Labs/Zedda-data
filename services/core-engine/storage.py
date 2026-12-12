"""
AutoSage Core Engine — Object Storage (S3 / MinIO + Local Disk Fallback)
Provides storage for datasets and model artifacts.

If MinIO/S3 is running, uploads to object storage.
If MinIO is not running locally, seamlessly falls back to local disk storage (./storage_data)
with zero delay or blocking timeouts.
"""

import os
import io
import pathlib
import boto3
from botocore.exceptions import ClientError, EndpointConnectionError, BotoCoreError
from botocore.config import Config
from config import settings
import logging

logger = logging.getLogger(__name__)

def _get_local_storage_dir() -> pathlib.Path:
    """Resolve and ensure local fallback storage directory from current settings."""
    local_dir = pathlib.Path(settings.LOCAL_STORAGE_DIR)
    local_dir.mkdir(parents=True, exist_ok=True)
    return local_dir

# Boto3 config with 0.5s connection timeout to avoid blocking server startup
FAST_BOTO_CONFIG = Config(
    connect_timeout=0.5,
    read_timeout=1.5,
    retries={"max_attempts": 1},
    signature_version="s3v4",
)


def _get_s3_client():
    """Create a boto3 S3 client with fast timeout settings."""
    kwargs = {
        "aws_access_key_id": settings.S3_ACCESS_KEY,
        "aws_secret_access_key": settings.S3_SECRET_KEY,
        "region_name": settings.S3_REGION,
        "config": FAST_BOTO_CONFIG,
    }
    if settings.S3_ENDPOINT_URL:
        kwargs["endpoint_url"] = settings.S3_ENDPOINT_URL

    return boto3.client("s3", **kwargs)


def _s3_configured() -> bool:
    return bool(settings.S3_ENDPOINT_URL and settings.S3_ENDPOINT_URL.strip())


def ensure_buckets_exist():
    """Create required S3/MinIO buckets on startup if reachable (non-blocking)."""
    if not _s3_configured():
        logger.info("S3_ENDPOINT_URL unset — using local disk storage")
        return
    try:
        client = _get_s3_client()
        for bucket in [settings.S3_BUCKET_DATASETS, settings.S3_BUCKET_MODELS]:
            try:
                client.head_bucket(Bucket=bucket)
            except ClientError:
                try:
                    client.create_bucket(Bucket=bucket)
                    logger.info(f"Created storage bucket: {bucket}")
                except Exception:
                    pass
    except Exception:
        logger.info("MinIO/S3 not detected — using local disk storage (./storage_data)")


def upload_file(
    file_bytes: bytes,
    bucket: str,
    object_key: str,
    content_type: str = "application/octet-stream",
) -> str:
    """
    Upload bytes to S3/MinIO if configured and available, or local disk fallback.
    """
    if _s3_configured():
        try:
            client = _get_s3_client()
            client.put_object(
                Bucket=bucket,
                Key=object_key,
                Body=file_bytes,
                ContentType=content_type,
            )
            logger.info(f"Uploaded object to S3: s3://{bucket}/{object_key}")
            return object_key
        except (EndpointConnectionError, BotoCoreError, Exception):
            pass

    local_path = _get_local_storage_dir() / bucket / object_key
    local_path.parent.mkdir(parents=True, exist_ok=True)
    with open(local_path, "wb") as f:
        f.write(file_bytes)
    logger.info(f"Uploaded object to local storage: {local_path}")
    return object_key


def download_file(bucket: str, object_key: str) -> bytes:
    """
    Download file bytes from S3/MinIO if configured and available, or local disk fallback.
    """
    if _s3_configured():
        try:
            client = _get_s3_client()
            response = client.get_object(Bucket=bucket, Key=object_key)
            return response["Body"].read()
        except (EndpointConnectionError, BotoCoreError, Exception):
            pass

    local_path = _get_local_storage_dir() / bucket / object_key
    if local_path.exists():
        with open(local_path, "rb") as f:
            return f.read()
    raise FileNotFoundError(f"Object not found in local storage: {object_key}")


def delete_file(bucket: str, object_key: str) -> None:
    """Delete a file from S3/MinIO or local disk."""
    if _s3_configured():
        try:
            client = _get_s3_client()
            client.delete_object(Bucket=bucket, Key=object_key)
            return
        except Exception:
            pass

    local_path = _get_local_storage_dir() / bucket / object_key
    if local_path.exists():
        local_path.unlink()


def file_exists(bucket: str, object_key: str) -> bool:
    """Verify whether an object exists in S3/MinIO or local fallback storage."""
    if not object_key:
        return False
    if _s3_configured():
        try:
            client = _get_s3_client()
            client.head_object(Bucket=bucket, Key=object_key)
            return True
        except Exception:
            pass
    local_path = _get_local_storage_dir() / bucket / object_key
    return local_path.exists()
