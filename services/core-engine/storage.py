"""
AutoSage Core Engine — Object Storage (S3 / MinIO + Explicit Local Disk Dev Mode)
Provides storage for datasets and model artifacts.

In production strict mode (or when S3_STRICT_MODE=True), S3 failures raise controlled
StorageBackendError exceptions rather than silently writing to container-local disk.
In non-strict local development mode without reachable S3, uses atomic local disk storage.
"""

import logging
import ntpath
import os
import pathlib
import posixpath
import re
import threading
import time
import uuid
from typing import Any, Callable, Optional, TypeVar

from config import settings

logger = logging.getLogger(__name__)

_BUCKET_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,62}$")

_CLIENT_LOCK = threading.Lock()
_S3_CLIENT_CACHE: dict[tuple[Any, ...], Any] = {}

_PERMANENT_S3_ERROR_CODES = frozenset({
    "AccessDenied",
    "AccountProblem",
    "AllAccessDisabled",
    "BucketAlreadyOwnedByYou",
    "ExpiredToken",
    "InvalidAccessKeyId",
    "InvalidBucketName",
    "InvalidSecurity",
    "NoSuchBucket",
    "NoSuchKey",
    "SignatureDoesNotMatch",
    "400",
    "401",
    "403",
    "404",
})
_PERMANENT_HTTP_STATUS_CODES = frozenset({400, 401, 403, 404, 409})

_T = TypeVar("_T")


class StorageBackendError(RuntimeError):
    """Controlled error raised when strict object storage operations fail."""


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

    if "\\" in object_key:
        raise ValueError("Invalid storage object key: backslash separator not allowed")
    if object_key.startswith("/") or posixpath.isabs(object_key) or ntpath.isabs(object_key):
        raise ValueError("Invalid storage object key: absolute paths are allowed only internally")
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
    """Return botocore Config with configurable connection/read timeouts and retries."""
    from botocore.config import Config

    connect_timeout = max(0.5, float(getattr(settings, "S3_CONNECT_TIMEOUT_SECONDS", 5.0)))
    read_timeout = max(1.0, float(getattr(settings, "S3_READ_TIMEOUT_SECONDS", 60.0)))
    max_attempts = max(1, int(getattr(settings, "S3_MAX_ATTEMPTS", 3)))
    return Config(
        connect_timeout=connect_timeout,
        read_timeout=read_timeout,
        retries={"max_attempts": max_attempts, "mode": "standard"},
        signature_version="s3v4",
    )


def reset_s3_client() -> None:
    """Clear the cached boto3 S3 client (useful for tests or credential rotation)."""
    with _CLIENT_LOCK:
        _S3_CLIENT_CACHE.clear()


def _get_s3_client():
    """Return a cached thread-safe boto3 S3 client keyed by active endpoint & credentials."""
    import boto3

    endpoint = (settings.S3_ENDPOINT_URL or "").strip()
    cache_key = (
        endpoint,
        settings.S3_ACCESS_KEY,
        settings.S3_SECRET_KEY,
        settings.S3_REGION,
        float(getattr(settings, "S3_CONNECT_TIMEOUT_SECONDS", 5.0)),
        float(getattr(settings, "S3_READ_TIMEOUT_SECONDS", 60.0)),
        int(getattr(settings, "S3_MAX_ATTEMPTS", 3)),
    )
    with _CLIENT_LOCK:
        cached = _S3_CLIENT_CACHE.get(cache_key)
        if cached is not None:
            return cached

        kwargs = {
            "aws_access_key_id": settings.S3_ACCESS_KEY,
            "aws_secret_access_key": settings.S3_SECRET_KEY,
            "region_name": settings.S3_REGION,
            "config": _get_boto_config(),
        }
        if endpoint:
            kwargs["endpoint_url"] = endpoint

        client = boto3.client("s3", **kwargs)
        _S3_CLIENT_CACHE.clear()
        _S3_CLIENT_CACHE[cache_key] = client
        return client


def _s3_configured() -> bool:
    return bool(settings.S3_ENDPOINT_URL and settings.S3_ENDPOINT_URL.strip())


def _is_s3_strict() -> bool:
    return bool(getattr(settings, "is_s3_strict", False))


def _extract_s3_error_info(exc: Exception) -> tuple[Optional[int], str]:
    response = getattr(exc, "response", None)
    if not isinstance(response, dict):
        return None, ""
    meta = response.get("ResponseMetadata") or {}
    status_code = meta.get("HTTPStatusCode")
    err = response.get("Error") or {}
    code = str(err.get("Code") or "")
    return status_code, code


def _is_not_found_error(exc: Exception) -> bool:
    status_code, code = _extract_s3_error_info(exc)
    return status_code == 404 or code in ("NoSuchKey", "NoSuchBucket", "NotFound", "404")


def _is_permanent_s3_error(exc: Exception) -> bool:
    if isinstance(exc, (ValueError, TypeError)):
        return True
    status_code, code = _extract_s3_error_info(exc)
    if status_code in _PERMANENT_HTTP_STATUS_CODES:
        return True
    if code in _PERMANENT_S3_ERROR_CODES:
        return True
    return False


def _call_s3_with_retry(operation_name: str, fn: Callable[[], _T]) -> _T:
    """Execute an S3 call with bounded transient retries and immediate fail-fast on permanent errors."""
    max_attempts = max(1, int(getattr(settings, "S3_MAX_ATTEMPTS", 3)))
    backoff = max(0.0, float(getattr(settings, "S3_RETRY_BACKOFF_SECONDS", 0.25)))
    last_exc: Optional[Exception] = None

    for attempt in range(max_attempts):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if _is_permanent_s3_error(exc) or attempt + 1 >= max_attempts:
                raise
            if backoff > 0:
                time.sleep(backoff * (2**attempt))

    assert last_exc is not None
    raise last_exc


def _atomic_write_local(local_path: pathlib.Path, file_bytes: bytes) -> None:
    """Atomically write bytes via temporary file so incomplete local uploads never corrupt objects."""
    local_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = local_path.with_name(f".{local_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp_path, "wb") as f:
            written = f.write(file_bytes)
            if written != len(file_bytes):
                raise IOError(f"Short local storage write: expected {len(file_bytes)} bytes, wrote {written}")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, local_path)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def ensure_buckets_exist() -> None:
    """Create required S3/MinIO buckets on startup if reachable; raise in strict mode on failure."""
    strict = _is_s3_strict()
    if not _s3_configured():
        if strict:
            raise StorageBackendError("S3_ENDPOINT_URL is required in strict storage mode")
        logger.info("S3_ENDPOINT_URL unset — using local disk storage")
        return

    try:
        from botocore.exceptions import ClientError

        client = _get_s3_client()
        for bucket in [settings.S3_BUCKET_DATASETS, settings.S3_BUCKET_MODELS]:
            try:
                _call_s3_with_retry("head_bucket", lambda b=bucket: client.head_bucket(Bucket=b))
            except ClientError as exc:
                if _is_not_found_error(exc):
                    _call_s3_with_retry("create_bucket", lambda b=bucket: client.create_bucket(Bucket=b))
                    logger.info(f"Created storage bucket: {bucket}")
                else:
                    raise
    except Exception as exc:
        if strict:
            raise StorageBackendError(f"Strict object storage bucket verification failed: {exc}") from exc
        logger.warning("MinIO/S3 unreachable during startup (%s) — using local disk fallback", exc)


def upload_file(
    file_bytes: bytes,
    bucket: str,
    object_key: str,
    content_type: str = "application/octet-stream",
) -> str:
    """Upload bytes to S3/MinIO (strict in production) or local disk fallback in dev mode."""
    clean_bucket, clean_key = validate_storage_key(bucket, object_key)
    local_path = resolve_safe_local_path(clean_bucket, clean_key)
    strict = _is_s3_strict()

    if _s3_configured():
        try:
            client = _get_s3_client()
            resp = _call_s3_with_retry(
                "put_object",
                lambda: client.put_object(
                    Bucket=clean_bucket,
                    Key=clean_key,
                    Body=file_bytes,
                    ContentType=content_type,
                ),
            )
            if isinstance(resp, dict):
                status = (resp.get("ResponseMetadata") or {}).get("HTTPStatusCode")
                if status is not None and int(status) >= 400:
                    raise StorageBackendError(f"S3 upload returned HTTP {status} for {clean_bucket}/{clean_key}")
            logger.info(f"Uploaded object to S3: s3://{clean_bucket}/{clean_key}")
            return clean_key
        except Exception as exc:
            if strict:
                raise StorageBackendError(
                    f"S3 upload failed for {clean_bucket}/{clean_key}: {exc.__class__.__name__}"
                ) from exc
            logger.warning("S3 upload failed (%s); falling back to local storage in non-strict mode", exc)
    elif strict:
        raise StorageBackendError("S3_ENDPOINT_URL is unset in strict storage mode")

    _atomic_write_local(local_path, file_bytes)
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
    """Download file bytes from S3/MinIO (strict in production) or local disk fallback in dev mode."""
    clean_bucket, clean_key = validate_storage_key(bucket, object_key)
    local_path = resolve_safe_local_path(clean_bucket, clean_key)
    strict = _is_s3_strict()

    if _s3_configured():
        try:
            client = _get_s3_client()
            response = _call_s3_with_retry(
                "get_object",
                lambda: client.get_object(Bucket=clean_bucket, Key=clean_key),
            )
            data = response["Body"].read()
            expected_len = response.get("ContentLength") if isinstance(response, dict) else None
            if expected_len is not None and len(data) != int(expected_len):
                raise StorageBackendError(
                    f"Incomplete S3 object download for {clean_bucket}/{clean_key}: expected {expected_len}, got {len(data)}"
                )
            return data
        except StorageBackendError:
            raise
        except Exception as exc:
            if strict:
                if _is_not_found_error(exc):
                    raise FileNotFoundError(f"Object not found in S3 storage: {clean_bucket}/{clean_key}") from exc
                raise StorageBackendError(
                    f"S3 download failed for {clean_bucket}/{clean_key}: {exc.__class__.__name__}"
                ) from exc
            if not _is_not_found_error(exc):
                logger.warning("S3 download failed (%s); trying local storage fallback", exc)
    elif strict:
        raise StorageBackendError("S3_ENDPOINT_URL is unset in strict storage mode")

    if local_path.exists():
        with open(local_path, "rb") as f:
            return f.read()
    raise FileNotFoundError(f"Object not found in local storage: {clean_key}")


def delete_file(bucket: str, object_key: str) -> None:
    """Delete a file from S3/MinIO (strict in production) or local disk fallback."""
    clean_bucket, clean_key = validate_storage_key(bucket, object_key)
    local_path = resolve_safe_local_path(clean_bucket, clean_key)
    strict = _is_s3_strict()

    if _s3_configured():
        try:
            client = _get_s3_client()
            _call_s3_with_retry(
                "delete_object",
                lambda: client.delete_object(Bucket=clean_bucket, Key=clean_key),
            )
            if not strict and local_path.exists():
                local_path.unlink()
            return
        except Exception as exc:
            if strict:
                if _is_not_found_error(exc):
                    return
                raise StorageBackendError(
                    f"S3 delete failed for {clean_bucket}/{clean_key}: {exc.__class__.__name__}"
                ) from exc
            logger.warning("S3 delete failed (%s); attempting local delete fallback", exc)
    elif strict:
        raise StorageBackendError("S3_ENDPOINT_URL is unset in strict storage mode")

    if local_path.exists():
        local_path.unlink()


def file_exists(bucket: str, object_key: str) -> bool:
    """Verify whether an object exists in S3/MinIO (strict in production) or local fallback."""
    if not object_key:
        return False
    clean_bucket, clean_key = validate_storage_key(bucket, object_key)
    local_path = resolve_safe_local_path(clean_bucket, clean_key)
    strict = _is_s3_strict()

    if _s3_configured():
        try:
            client = _get_s3_client()
            _call_s3_with_retry(
                "head_object",
                lambda: client.head_object(Bucket=clean_bucket, Key=clean_key),
            )
            return True
        except Exception as exc:
            if strict:
                if _is_not_found_error(exc):
                    return False
                raise StorageBackendError(
                    f"S3 head_object failed for {clean_bucket}/{clean_key}: {exc.__class__.__name__}"
                ) from exc
            if not _is_not_found_error(exc):
                logger.warning("S3 head_object failed (%s); checking local storage fallback", exc)
    elif strict:
        raise StorageBackendError("S3_ENDPOINT_URL is unset in strict storage mode")

    return local_path.exists()
