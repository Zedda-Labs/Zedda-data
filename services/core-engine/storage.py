"""
AutoSage Core Engine — Object Storage (S3 / MinIO + Local Disk Fallback)
Provides storage for datasets and model artifacts.

If MinIO/S3 is running, uploads to object storage.
If MinIO is not running locally, seamlessly falls back to local disk storage (./storage_data)
with zero delay or blocking timeouts.
"""

import os
import io
import ntpath
import pathlib
import posixpath
import re
from config import settings
import logging

logger = logging.getLogger(__name__)

_BUCKET_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,62}$")


def _get_local_storage_dir() -> pathlib.Path:
    """Resolve and ensure local fallback storage directory from current settings."""
    local_dir = pathlib.Path(settings.LOCAL_STORAGE_DIR)
    local_dir.mkdir(parents=True, exist_ok=True)
    return local_dir


def validate_storage_key(bucket: str, object_key: str) -> tuple[str, str]:
    """Validate S3/local bucket name and object key against traversal and injection."""
    clean_bucket = (bucket or "").strip()
    if not clean_bucket or not _BUCKET_NAME_RE.match(clean_bucket) or ".." in clean_bucket:
        raise ValueError(f"Invalid storage bucket name: {bucket!r}")

    if not isinstance(object_key, str) or not object_key or "\x00" in object_key:
        raise ValueError("Invalid storage object key")

    # Reject Windows separators, absolute paths, drive letters, and traversal segments
    if "\\" in object_key:
        raise ValueError("Invalid storage object key: backslash separator not allowed")
    if object_key.startswith("/") or posixpath.isabs(object_key) or ntpath.isabs(object_key):
        raise ValueError("Invalid storage object key: absolute paths are not allowed")
    drive, _ = ntpath.splitdrive(object_key)
    if drive:
        raise ValueError("Invalid storage object key: drive prefix not allowed")

    parts = object_key.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError("Invalid storage object key: invalid path segment")

    return clean_bucket, "/".join(parts)


def resolve_safe_local_path(bucket: str, object_key: str) -> pathlib.Path:
    """Resolve a local storage file path and guarantee containment within LOCAL_STORAGE_DIR."""
    clean_bucket, clean_key = validate_storage_key(bucket, object_key)
    base_dir = _get_local_storage_dir().resolve()
    bucket_dir = base_dir / clean_bucket
    resolved_bucket = bucket_dir.resolve()
    if not resolved_bucket.is_relative_to(base_dir) or resolved_bucket == base_dir:
        raise ValueError("Storage bucket escapes storage root")

    candidate = resolved_bucket.joinpath(*clean_key.split("/"))
    resolved_target = candidate.resolve()
    if not resolved_target.is_relative_to(resolved_bucket) or resolved_target == resolved_bucket:
        raise ValueError("Storage object key escapes bucket storage root")
    return resolved_target


def _get_boto_config():
    """Return a lazily constructed botocore Config with 0.5s connection timeout."""
    from botocore.config import Config

    return Config(
        connect_timeout=0.5,
        read_timeout=1.5,
        retries={"max_attempts": 1},
        signature_version="s3v4",
    )


def _get_s3_client():
    """Create a boto3 S3 client with fast timeout settings."""
    import boto3

    kwargs = {
        "aws_access_key_id": settings.S3_ACCESS_KEY,
        "aws_secret_access_key": settings.S3_SECRET_KEY,
        "region_name": settings.S3_REGION,
        "config": _get_boto_config(),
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
        from botocore.exceptions import ClientError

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
    clean_bucket, clean_key = validate_storage_key(bucket, object_key)
    local_path = resolve_safe_local_path(clean_bucket, clean_key)

    if _s3_configured():
        try:
            client = _get_s3_client()
            client.put_object(
                Bucket=clean_bucket,
                Key=clean_key,
                Body=file_bytes,
                ContentType=content_type,
            )
            logger.info(f"Uploaded object to S3: s3://{clean_bucket}/{clean_key}")
            return clean_key
        except Exception:
            pass

    local_path.parent.mkdir(parents=True, exist_ok=True)
    with open(local_path, "wb") as f:
        f.write(file_bytes)
    logger.info(f"Uploaded object to local storage: {local_path}")
    return clean_key


def upload_local_file(
    src_path: str | pathlib.Path,
    bucket: str,
    object_key: str,
    content_type: str = "application/octet-stream",
) -> str:
    """Stream an existing file on disk directly to S3/MinIO or local storage without buffering it in RAM."""
    import shutil

    clean_bucket, clean_key = validate_storage_key(bucket, object_key)
    local_path = resolve_safe_local_path(clean_bucket, clean_key)
    src = pathlib.Path(src_path)

    if _s3_configured():
        try:
            client = _get_s3_client()
            client.upload_file(
                str(src),
                clean_bucket,
                clean_key,
                ExtraArgs={"ContentType": content_type},
            )
            logger.info(f"Uploaded object to S3 from disk: s3://{clean_bucket}/{clean_key}")
            return clean_key
        except Exception:
            pass

    local_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, local_path)
    logger.info(f"Uploaded object to local storage from disk: {local_path}")
    return clean_key


def download_file(bucket: str, object_key: str) -> bytes:
    """
    Download file bytes from S3/MinIO if configured and available, or local disk fallback.
    """
    clean_bucket, clean_key = validate_storage_key(bucket, object_key)
    local_path = resolve_safe_local_path(clean_bucket, clean_key)

    if _s3_configured():
        try:
            client = _get_s3_client()
            response = client.get_object(Bucket=clean_bucket, Key=clean_key)
            return response["Body"].read()
        except Exception:
            pass

    if local_path.exists():
        with open(local_path, "rb") as f:
            return f.read()
    raise FileNotFoundError(f"Object not found in local storage: {clean_key}")


def delete_file(bucket: str, object_key: str) -> None:
    """Delete a file from S3/MinIO or local disk."""
    clean_bucket, clean_key = validate_storage_key(bucket, object_key)
    local_path = resolve_safe_local_path(clean_bucket, clean_key)

    if _s3_configured():
        try:
            client = _get_s3_client()
            client.delete_object(Bucket=clean_bucket, Key=clean_key)
            return
        except Exception:
            pass

    if local_path.exists():
        local_path.unlink()


def file_exists(bucket: str, object_key: str) -> bool:
    """Verify whether an object exists in S3/MinIO or local fallback storage."""
    if not object_key:
        return False
    clean_bucket, clean_key = validate_storage_key(bucket, object_key)
    local_path = resolve_safe_local_path(clean_bucket, clean_key)

    if _s3_configured():
        try:
            client = _get_s3_client()
            client.head_object(Bucket=clean_bucket, Key=clean_key)
            return True
        except Exception:
            pass
    return local_path.exists()
