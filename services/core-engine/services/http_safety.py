"""
HTTP Response Header Safety (BE-02), Credential Redaction & Correlation IDs (BE-06).
"""

import contextvars
import logging
import posixpath
import re
import uuid
from typing import Optional
from urllib.parse import quote

_REQUEST_ID_CTX: contextvars.ContextVar[str] = contextvars.ContextVar("autosage_request_id", default="")

_CTRL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_VALID_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{4,64}$")

_URL_CREDS_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^/\s:@]+):([^/\s@]+)@")
_KV_SECRET_RE = re.compile(
    r"(?i)\b(password|passwd|pwd|secret|api_key|apikey|access_token|refresh_token|authorization)\s*([=:])\s*([^\s,;'\"]+)"
)
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+=*")
_KNOWN_TOKEN_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{8,}|asg_[A-Za-z0-9_-]{8,}|sec_live_[A-Za-z0-9_-]{8,}|whsec_[A-Za-z0-9_-]{8,}|gh[pousr]_[A-Za-z0-9_]{12,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{16,})\b"
)


def sanitize_request_id(raw_id: Optional[str]) -> str:
    candidate = _CTRL_CHARS_RE.sub("", str(raw_id or "")).strip()
    if _VALID_REQUEST_ID_RE.match(candidate):
        return candidate
    return uuid.uuid4().hex[:16]


def set_request_id(request_id: str) -> contextvars.Token:
    return _REQUEST_ID_CTX.set(request_id)


def reset_request_id(token: contextvars.Token) -> None:
    _REQUEST_ID_CTX.reset(token)


def get_request_id() -> str:
    return _REQUEST_ID_CTX.get() or ""


def redact_sensitive_text(text: object) -> str:
    """Scrub passwords, DSN userinfo, tokens, and API secrets from text before logging or error emission."""
    raw = _CTRL_CHARS_RE.sub(" ", str(text or ""))
    redacted = _URL_CREDS_RE.sub(r"\1***:***@", raw)
    redacted = _KV_SECRET_RE.sub(r"\1\2***", redacted)
    redacted = _BEARER_RE.sub("Bearer ***", redacted)
    redacted = _KNOWN_TOKEN_RE.sub("***", redacted)
    return redacted


class CredentialRedactingFilter(logging.Filter):
    """Best-effort log record filter scrubbing credentials from log messages and args."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
            scrubbed = redact_sensitive_text(rendered)
            if scrubbed != rendered:
                record.msg = scrubbed
                record.args = ()
        except Exception:
            pass
        return True


def safe_internal_error_detail(
    public_message: str,
    exc: Exception,
    *,
    logger_obj: Optional[logging.Logger] = None,
) -> str:
    """Log redacted server-side exception details with correlation ID and return safe message to callers."""
    req_id = get_request_id() or uuid.uuid4().hex[:12]
    log = logger_obj or logging.getLogger("autosage.errors")
    log.error(
        "[req=%s] %s (%s): %s",
        req_id,
        public_message,
        exc.__class__.__name__,
        redact_sensitive_text(str(exc)),
    )
    return f"{public_message} (reference: {req_id})"


def sanitize_download_filename(raw_name: Optional[str], ext: str = "", fallback: str = "download") -> tuple[str, str]:
    """Return (ascii_fallback_filename, utf8_filename) safe for Content-Disposition headers."""
    clean = _CTRL_CHARS_RE.sub("", str(raw_name or "")).strip()
    clean = clean.replace("\\", "/")
    if "/" in clean:
        parts = [p for p in clean.split("/") if p and p not in (".", "..")]
        clean = parts[-1] if parts else ""

    clean = clean.replace('"', "").replace("'", "").replace(";", "").strip(" .")
    if not clean:
        clean = fallback

    norm_ext = (ext or "").strip().lstrip(".").lower()
    if norm_ext:
        suffix = f".{norm_ext}"
        if not clean.lower().endswith(suffix):
            clean = f"{clean}{suffix}"

    ascii_chars = [ch if 32 <= ord(ch) <= 126 else "_" for ch in clean]
    ascii_name = "".join(ascii_chars).strip(" .")
    if not ascii_name or ascii_name.startswith("."):
        ascii_name = f"{fallback}.{norm_ext}" if norm_ext else fallback
    if len(ascii_name) > 180:
        ascii_name = f"{ascii_name[:160]}.{norm_ext}" if norm_ext else ascii_name[:180]

    return ascii_name, clean


def build_content_disposition(raw_name: Optional[str], ext: str = "", fallback: str = "download") -> str:
    """Build an injection-proof Content-Disposition attachment header with RFC 5987 UTF-8 support."""
    ascii_name, utf8_name = sanitize_download_filename(raw_name, ext=ext, fallback=fallback)
    encoded = quote(utf8_name, safe="")
    return f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{encoded}"
