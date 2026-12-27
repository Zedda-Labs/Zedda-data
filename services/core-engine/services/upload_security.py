"""
AutoSage Core Engine — Bounded Upload Streaming & Bomb-Safe Decompression (SEC-16)
"""

import io
import ntpath
import pathlib
import posixpath
import tempfile
from typing import Iterable, List, Optional, Tuple
import zipfile
import zlib

from fastapi import HTTPException, Request, UploadFile

_DEFAULT_CHUNK_BYTES = 1024 * 1024
_ZIP_READ_CHUNK_BYTES = 64 * 1024


async def read_upload_bounded(
    upload: UploadFile,
    *,
    max_bytes: int,
    label: str = "Uploaded file",
    quota_exceeded_status: int = 413,
) -> bytes:
    """Stream multipart UploadFile into memory while aborting immediately past `max_bytes`."""
    declared_size = getattr(upload, "size", None)
    if isinstance(declared_size, int) and declared_size > max_bytes:
        raise HTTPException(
            status_code=quota_exceeded_status,
            detail=f"{label} exceeds maximum allowed size of {max(1, max_bytes // (1024 * 1024))} MB",
        )

    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(_DEFAULT_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=quota_exceeded_status,
                detail=f"{label} exceeds maximum allowed size of {max(1, max_bytes // (1024 * 1024))} MB",
            )
        chunks.append(chunk)
    return b"".join(chunks)


async def stream_upload_to_tempfile(
    upload: UploadFile,
    *,
    max_bytes: int,
    suffix: str = "",
    label: str = "Uploaded file",
    quota_exceeded_status: int = 413,
) -> Tuple[pathlib.Path, int]:
    """Stream multipart UploadFile directly to a temporary file on disk, enforcing `max_bytes`.

    Deletes the temporary file immediately if the limit is exceeded or an error occurs.
    """
    declared_size = getattr(upload, "size", None)
    if isinstance(declared_size, int) and declared_size > max_bytes:
        raise HTTPException(
            status_code=quota_exceeded_status,
            detail=f"{label} exceeds maximum allowed size of {max(1, max_bytes // (1024 * 1024))} MB",
        )

    tmp = tempfile.NamedTemporaryFile(mode="wb", suffix=suffix, delete=False)
    tmp_path = pathlib.Path(tmp.name)
    total = 0
    try:
        while True:
            chunk = await upload.read(_DEFAULT_CHUNK_BYTES)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise HTTPException(
                    status_code=quota_exceeded_status,
                    detail=f"{label} exceeds maximum allowed size of {max(1, max_bytes // (1024 * 1024))} MB",
                )
            tmp.write(chunk)
        tmp.close()
        return tmp_path, total
    except BaseException:
        try:
            tmp.close()
        except OSError:
            pass
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


async def read_request_body_bounded(
    request: Request,
    *,
    max_bytes: int,
    label: str = "Request body",
) -> bytes:
    """Stream ASGI Request body with a hard ceiling before decompression or JSON parsing."""
    cl = request.headers.get("content-length")
    if cl and cl.strip().isdigit() and int(cl.strip()) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"{label} exceeds maximum allowed size of {max(1, max_bytes // (1024 * 1024))} MB",
        )

    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        if not chunk:
            continue
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"{label} exceeds maximum allowed size of {max(1, max_bytes // (1024 * 1024))} MB",
            )
        chunks.append(chunk)
    return b"".join(chunks)


async def stream_upload_to_tempfile(
    upload: UploadFile,
    *,
    max_bytes: int,
    suffix: str = "",
    label: str = "Uploaded file",
    quota_exceeded_status: int = 413,
) -> Tuple[pathlib.Path, int]:
    """Stream multipart UploadFile directly to a temporary file on disk, enforcing `max_bytes`.

    Deletes the temporary file immediately if the limit is exceeded or an error occurs.
    """
    declared_size = getattr(upload, "size", None)
    if isinstance(declared_size, int) and declared_size > max_bytes:
        raise HTTPException(
            status_code=quota_exceeded_status,
            detail=f"{label} exceeds maximum allowed size of {max(1, max_bytes // (1024 * 1024))} MB",
        )

    tmp = tempfile.NamedTemporaryFile(mode="wb", suffix=suffix, delete=False)
    tmp_path = pathlib.Path(tmp.name)
    total = 0
    try:
        while True:
            chunk = await upload.read(_DEFAULT_CHUNK_BYTES)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise HTTPException(
                    status_code=quota_exceeded_status,
                    detail=f"{label} exceeds maximum allowed size of {max(1, max_bytes // (1024 * 1024))} MB",
                )
            tmp.write(chunk)
        tmp.close()
        return tmp_path, total
    except BaseException:
        try:
            tmp.close()
        except OSError:
            pass
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def decompress_gzip_bounded(
    compressed_bytes: bytes,
    *,
    max_compressed_bytes: int,
    max_decompressed_bytes: int,
) -> bytes:
    """Incrementally decompress gzip input with strict compressed & decompressed ceilings."""
    if len(compressed_bytes) > max_compressed_bytes:
        raise HTTPException(status_code=413, detail="Compressed telemetry payload exceeds limit")

    decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
    out_chunks: list[bytes] = []
    total_out = 0
    mv = memoryview(compressed_bytes)
    offset = 0
    in_step = 64 * 1024

    try:
        while offset < len(mv):
            slice_bytes = bytes(mv[offset : offset + in_step])
            offset += in_step
            remaining_allowance = max_decompressed_bytes - total_out + 1
            part = decomp.decompress(slice_bytes, remaining_allowance)
            if part:
                total_out += len(part)
                if total_out > max_decompressed_bytes:
                    raise HTTPException(status_code=413, detail="Decompressed telemetry payload exceeds 10MB limit")
                out_chunks.append(part)
            while decomp.unconsumed_tail:
                remaining_allowance = max_decompressed_bytes - total_out + 1
                if remaining_allowance <= 0:
                    raise HTTPException(status_code=413, detail="Decompressed telemetry payload exceeds 10MB limit")
                tail_part = decomp.decompress(decomp.unconsumed_tail, remaining_allowance)
                total_out += len(tail_part)
                if total_out > max_decompressed_bytes:
                    raise HTTPException(status_code=413, detail="Decompressed telemetry payload exceeds 10MB limit")
                if tail_part:
                    out_chunks.append(tail_part)
                if not tail_part and decomp.unconsumed_tail:
                    raise HTTPException(status_code=413, detail="Decompressed telemetry payload exceeds 10MB limit")

        tail = decomp.flush(max_decompressed_bytes - total_out + 1)
        if tail:
            total_out += len(tail)
            if total_out > max_decompressed_bytes:
                raise HTTPException(status_code=413, detail="Decompressed telemetry payload exceeds 10MB limit")
            out_chunks.append(tail)

        if not decomp.eof:
            raise HTTPException(status_code=400, detail="Truncated or incomplete gzip telemetry stream")
    except HTTPException:
        raise
    except zlib.error as e:
        raise HTTPException(status_code=400, detail=f"Invalid gzip telemetry body: {e}") from e

    return b"".join(out_chunks)


def is_safe_archive_member_path(member_name: str) -> bool:
    raw = str(member_name or "")
    if not raw or "\x00" in raw:
        return False
    if raw.startswith(("/", "\\")) or posixpath.isabs(raw) or ntpath.isabs(raw):
        return False
    drive, _ = ntpath.splitdrive(raw)
    if drive:
        return False
    parts = [p for p in raw.replace("\\", "/").split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        return False
    return True


def safe_iter_zip_entries(
    zip_bytes: bytes,
    *,
    max_entries: int = 5000,
    max_file_bytes: int = 25 * 1024 * 1024,
    max_total_uncompressed_bytes: int = 200 * 1024 * 1024,
    max_compression_ratio: float = 100.0,
    allowed_extensions: Optional[Iterable[str]] = None,
) -> List[Tuple[List[str], str, bytes]]:
    """
    Validate and safely extract ZIP archive entries without zip-bomb memory exhaustion or path traversal.
    Returns `[(path_parts, filename, raw_bytes), ...]`.
    """
    if len(zip_bytes) > max_total_uncompressed_bytes:
        raise ValueError("ZIP archive exceeds maximum total size limit")

    ext_allow = {e.lower() for e in allowed_extensions} if allowed_extensions is not None else None
    results: List[Tuple[List[str], str, bytes]] = []
    running_total = 0
    file_count = 0

    try:
        zf_ctx = zipfile.ZipFile(io.BytesIO(zip_bytes), "r")
    except zipfile.BadZipFile as e:
        raise ValueError(f"Invalid ZIP archive: {e}") from e

    with zf_ctx as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue

            # Reject symlinks inside ZIPs (Unix mode 0120000 in upper 16 bits)
            unix_mode = (info.external_attr >> 16) & 0o170000
            if unix_mode == 0o120000:
                raise ValueError(f"Symlink entries are forbidden in ZIP archive: '{info.filename}'")

            if not is_safe_archive_member_path(info.filename):
                raise ValueError(f"Unsafe ZIP archive member path: '{info.filename}'")

            parts = [p for p in info.filename.replace("\\", "/").split("/") if p]
            if any(p.startswith("__MACOSX") or p.startswith(".") for p in parts):
                continue

            file_count += 1
            if file_count > max_entries:
                raise ValueError(f"ZIP archive exceeds maximum entry count ({max_entries})")

            fname = parts[-1]
            ext = "." + fname.rsplit(".", 1)[-1].lower() if "." in fname else ""
            if ext_allow is not None and ext not in ext_allow:
                raise ValueError(f"Disallowed file type '{ext or 'none'}' in ZIP archive: '{fname}'")

            # Pre-check declared sizes and ratio before decompressing
            if info.file_size > max_file_bytes:
                raise ValueError(f"ZIP entry '{fname}' exceeds per-file limit ({max_file_bytes} bytes)")
            if running_total + info.file_size > max_total_uncompressed_bytes:
                raise ValueError("ZIP archive uncompressed contents exceed total size limit")
            if info.compress_size > 0 and (info.file_size / info.compress_size) > max_compression_ratio:
                raise ValueError(f"ZIP entry '{fname}' exceeds safe compression ratio limit")

            # Stream entry defensively because forged headers can misstate file_size
            entry_chunks: list[bytes] = []
            entry_len = 0
            with zf.open(info, "r") as zf_stream:
                while True:
                    chunk = zf_stream.read(_ZIP_READ_CHUNK_BYTES)
                    if not chunk:
                        break
                    entry_len += len(chunk)
                    if entry_len > max_file_bytes:
                        raise ValueError(f"ZIP entry '{fname}' exceeded per-file uncompressed limit")
                    if running_total + entry_len > max_total_uncompressed_bytes:
                        raise ValueError("ZIP archive exceeded total uncompressed size limit")
                    comp_denom = max(1, int(info.compress_size))
                    if entry_len > 1024 * 1024 and (entry_len / comp_denom) > max_compression_ratio:
                        raise ValueError(f"ZIP entry '{fname}' triggered decompression ratio limit")
                    entry_chunks.append(chunk)

            running_total += entry_len
            results.append((parts, fname, b"".join(entry_chunks)))

    return results

