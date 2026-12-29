"""
Production Security Headers, Production Docs Guard, and Rate-Limiting Middleware (INFRA-07).
"""

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse
from fastapi import Request

from config import settings
from services.http_safety import reset_request_id, sanitize_request_id, set_request_id
from services.rate_limit_service import RateLimitBackendUnavailable, check_rate_limit, is_https_request

_DOCS_PATHS = frozenset({"/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json"})


class SecurityHardeningMiddleware(BaseHTTPMiddleware):
    """Apply HTTP security headers, production docs restriction, and rate limits."""

    async def dispatch(self, request: Request, call_next):
        path = request.url.path.rstrip("/") or "/"
        request_id = sanitize_request_id(request.headers.get("x-request-id"))
        token = set_request_id(request_id)
        try:
            # 1. Disable interactive API docs in production unless explicitly enabled
            if settings.is_production and not settings.docs_enabled and path in _DOCS_PATHS:
                resp = JSONResponse(status_code=404, content={"detail": "Not found"})
                resp.headers["X-Request-ID"] = request_id
                return resp

            # 2. Apply configurable distributed/local rate limiting
            rl_meta = None
            try:
                rl_meta = await check_rate_limit(request)
            except RateLimitBackendUnavailable:
                resp = JSONResponse(
                    status_code=503,
                    content={"detail": "Service temporarily unavailable (rate limit backend offline)"},
                )
                resp.headers["X-Request-ID"] = request_id
                return resp

            if rl_meta is not None and not rl_meta["allowed"]:
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Rate limit exceeded. Please retry later."},
                    headers={
                        "Retry-After": str(rl_meta["reset"]),
                        "X-RateLimit-Limit": str(rl_meta["limit"]),
                        "X-RateLimit-Remaining": "0",
                        "X-RateLimit-Reset": str(rl_meta["reset"]),
                        "X-Request-ID": request_id,
                    },
                )

            response = await call_next(request)

            # 3. Standard security headers & request correlation ID
            response.headers.setdefault("X-Request-ID", request_id)
            response.headers.setdefault("X-Content-Type-Options", "nosniff")
            response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
            response.headers.setdefault("X-Frame-Options", "DENY")
            response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")

            if settings.CSP_POLICY and path not in _DOCS_PATHS:
                response.headers.setdefault("Content-Security-Policy", settings.CSP_POLICY)

            if settings.is_production and is_https_request(request):
                response.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")

            if rl_meta is not None:
                response.headers.setdefault("X-RateLimit-Limit", str(rl_meta["limit"]))
                response.headers.setdefault("X-RateLimit-Remaining", str(rl_meta["remaining"]))
                response.headers.setdefault("X-RateLimit-Reset", str(rl_meta["reset"]))

            return response
        finally:
            reset_request_id(token)
