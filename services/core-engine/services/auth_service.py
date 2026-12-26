"""
AutoSage Core Engine — Authentication, JWT, Personal API Keys, Fernet Crypto & Tenant RBAC
"""

import base64
from dataclasses import dataclass
import hashlib
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Optional

import bcrypt
from cryptography.fernet import Fernet, MultiFernet
from fastapi import Depends, HTTPException, Request, status
from jose import JWTError, jwt
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from config import settings
from database import get_db
from models.orm_models import Project, User, OrgMembership

ADMIN_OR_DS_ROLES = ("admin", "data_scientist")
WRITE_ROLES = ("admin", "data_scientist", "analyst")
ALL_ROLES = ("admin", "data_scientist", "analyst", "viewer")


def hash_password(password: str) -> str:
    pw_bytes = password.encode("utf-8")[:72]
    return bcrypt.hashpw(pw_bytes, bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, hashed_password: Optional[str]) -> bool:
    if not hashed_password:
        return False
    try:
        pw_bytes = password.encode("utf-8")[:72]
        return bcrypt.checkpw(pw_bytes, hashed_password.encode("utf-8"))
    except Exception:
        return False


def generate_personal_api_key() -> str:
    return f"asg_{secrets.token_urlsafe(32)}"


def hash_personal_api_key(plaintext_key: str) -> str:
    """Store only SHA-256 digests of personal `asg_` API keys in the database."""
    return "sha256:" + hashlib.sha256(plaintext_key.encode("utf-8")).hexdigest()


def generate_invitation_token() -> str:
    return f"inv_{secrets.token_urlsafe(32)}"


def hash_invitation_token(raw_token: str) -> str:
    """Store only SHA-256 digests of organization invitation tokens in the database."""
    return "sha256:" + hashlib.sha256((raw_token or "").strip().encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AuthContext:
    """Immutable request-scoped authentication identity isolated from ORM User mutations."""

    id: str
    email: str
    name: Optional[str]
    org_id: Optional[str]
    role: str
    is_active: bool = True
    auth_method: str = "jwt"
    has_api_key: bool = False



_PLACEHOLDER_SECRETS = frozenset({
    "change-me-to-a-long-random-secret-key",
    "change-me-to-a-long-random-secret-key-for-production",
    "autosage-production-secret-key-change-me",
    "change-me-to-a-dedicated-fernet-encryption-key",
    "change-this-in-production-use-strong-random-key",
})


def _build_fernet(secret_or_key: str) -> Fernet:
    raw = (secret_or_key or "").strip()
    if not raw:
        raise ValueError("Encryption secret/key cannot be empty")
    if len(raw) == 44:
        try:
            decoded = base64.urlsafe_b64decode(raw.encode("ascii"))
            if len(decoded) == 32:
                return Fernet(raw.encode("ascii"))
        except Exception:
            pass
    digest = hashlib.sha256(raw.encode("utf-8")).digest()
    return Fernet(base64.urlsafe_b64encode(digest))


def validate_encryption_config() -> None:
    """Validate dedicated encryption key configuration (fail-fast in production)."""
    primary = (getattr(settings, "ENCRYPTION_KEY", "") or "").strip()
    jwt_secret = (getattr(settings, "SECRET_KEY", "") or "").strip()
    if settings.is_production:
        if not primary or primary in _PLACEHOLDER_SECRETS or len(primary) < 32:
            raise RuntimeError(
                "Production misconfiguration: ENCRYPTION_KEY must be set to a strong key (>=32 chars or Fernet key)"
            )
        if jwt_secret and primary == jwt_secret:
            raise RuntimeError(
                "Production misconfiguration: ENCRYPTION_KEY must be distinct from JWT SECRET_KEY"
            )


def _get_keyring_fernets() -> list[Fernet]:
    validate_encryption_config()
    primary_raw = (getattr(settings, "ENCRYPTION_KEY", "") or "").strip()
    jwt_secret = (getattr(settings, "SECRET_KEY", "") or "").strip()

    fernets: list[Fernet] = []
    if primary_raw:
        fernets.append(_build_fernet(primary_raw))
    else:
        # Non-production local/dev fallback: separate domain from legacy JWT SECRET_KEY
        dev_derived = hashlib.sha256(f"autosage-dev-encryption:{jwt_secret}".encode("utf-8")).hexdigest()
        fernets.append(_build_fernet(dev_derived))

    for fallback_raw in getattr(settings, "encryption_fallback_keys_list", []):
        fernets.append(_build_fernet(fallback_raw))

    if getattr(settings, "ALLOW_LEGACY_SECRET_KEY_DECRYPTION", True) and jwt_secret:
        fernets.append(_build_fernet(jwt_secret))

    return fernets


def _get_fernet() -> MultiFernet:
    return MultiFernet(_get_keyring_fernets())


def encrypt_secret(plaintext: str) -> str:
    return _get_fernet().encrypt(plaintext.encode("utf-8")).decode("utf-8")


def decrypt_secret(ciphertext: str) -> str:
    return _get_fernet().decrypt(ciphertext.encode("utf-8")).decode("utf-8")


def rotate_ciphertext(ciphertext: str) -> str:
    """Re-encrypt an existing fallback/legacy ciphertext under the current primary ENCRYPTION_KEY."""
    return _get_fernet().rotate(ciphertext.encode("utf-8")).decode("utf-8")


async def rotate_all_encrypted_records(db: AsyncSession) -> dict[str, int]:
    """Safely re-encrypt stored connector, alert webhook, and LLM provider credentials onto the primary key."""
    from models.orm_models import AlertChannel, DataConnection, OrgProviderKey

    counts = {"data_connections": 0, "alert_channels": 0, "org_provider_keys": 0}
    for row in (await db.execute(select(DataConnection))).scalars().all():
        if row.encrypted_config:
            row.encrypted_config = rotate_ciphertext(row.encrypted_config)
            counts["data_connections"] += 1
    for row in (await db.execute(select(AlertChannel))).scalars().all():
        if row.encrypted_url:
            row.encrypted_url = rotate_ciphertext(row.encrypted_url)
            counts["alert_channels"] += 1
    for row in (await db.execute(select(OrgProviderKey))).scalars().all():
        if row.encrypted_api_key:
            row.encrypted_api_key = rotate_ciphertext(row.encrypted_api_key)
            counts["org_provider_keys"] += 1
    await db.flush()
    return counts


def create_access_token(
    user_id: str,
    email: str,
    org_id: Optional[str],
    role: str,
    expires_minutes: Optional[int] = None,
) -> str:
    now = datetime.now(timezone.utc)
    exp = now + timedelta(minutes=expires_minutes or settings.JWT_EXPIRE_MINUTES)
    payload = {
        "sub": user_id,
        "email": email,
        "org_id": org_id,
        "role": role,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }
    return jwt.encode(payload, settings.SECRET_KEY, algorithm=settings.JWT_ALGORITHM)


def decode_access_token(token: str) -> dict:
    try:
        return jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.JWT_ALGORITHM])
    except JWTError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid or expired JWT token: {e}",
        )


def _extract_user_credential(request: Request) -> Optional[str]:
    auth_header = request.headers.get("Authorization") or ""
    if auth_header.lower().startswith("bearer "):
        token = auth_header.split(" ", 1)[1].strip()
        # Deployment prediction keys start with sec_live_ and are NOT user JWTs/API keys
        if token and not token.startswith("sec_live_"):
            return token
    x_api_key = (request.headers.get("X-API-Key") or "").strip()
    if x_api_key and not x_api_key.startswith("sec_live_"):
        return x_api_key
    return None


async def get_optional_user(
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> Optional[AuthContext]:
    """
    Resolve an immutable request-scoped AuthContext from Bearer JWT or X-API-Key (`asg_...`).
    - If a credential IS supplied and invalid -> raises 401/403.
    - If NO credential is supplied -> returns None unless settings.REQUIRE_AUTH is True.
    - Never mutates attached SQLAlchemy User rows during request authentication.
    """
    token = _extract_user_credential(request)
    if not token:
        if settings.REQUIRE_AUTH:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required",
            )
        return None

    if token.startswith("asg_"):
        key_hash = hash_personal_api_key(token)
        res = await db.execute(select(User).where(User.api_key.in_([key_hash, token])))
        user = res.scalar_one_or_none()
        if not user or not user.is_active:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or revoked personal API key",
            )
        active_org_id = user.org_id
        active_role = user.role or "viewer"
        if active_org_id:
            mem = (
                await db.execute(
                    select(OrgMembership)
                    .where(OrgMembership.user_id == user.id)
                    .where(OrgMembership.org_id == active_org_id)
                )
            ).scalar_one_or_none()
            if mem:
                active_role = mem.role
        return AuthContext(
            id=user.id,
            email=user.email,
            name=user.name,
            org_id=active_org_id,
            role=active_role,
            is_active=bool(user.is_active),
            auth_method="api_key",
            has_api_key=bool(user.api_key),
        )

    payload = decode_access_token(token)
    user_id = payload.get("sub")
    if not user_id:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Malformed token subject")

    user = await db.get(User, user_id)
    if not user or not user.is_active:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User not found or inactive")

    active_org_id = user.org_id
    active_role = user.role or "viewer"
    token_org_id = payload.get("org_id")
    if token_org_id:
        mem = (
            await db.execute(
                select(OrgMembership)
                .where(OrgMembership.user_id == user.id)
                .where(OrgMembership.org_id == token_org_id)
            )
        ).scalar_one_or_none()
        if not mem:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Organization membership is missing or revoked for token organization",
            )
        active_org_id = mem.org_id
        active_role = mem.role
    elif payload.get("role") and not user.role:
        active_role = payload["role"]

    return AuthContext(
        id=user.id,
        email=user.email,
        name=user.name,
        org_id=active_org_id,
        role=active_role,
        is_active=bool(user.is_active),
        auth_method="jwt",
        has_api_key=bool(user.api_key),
    )


async def get_current_user(user: Optional[AuthContext] = Depends(get_optional_user)) -> AuthContext:
    """Strictly require an authenticated request context (JWT or personal API key)."""
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required (Bearer JWT or X-API-Key)",
        )
    return user


async def get_persistent_user(db: AsyncSession, auth_user: AuthContext) -> User:
    """Load the writable ORM User row explicitly for credential or default-org mutations."""
    user = await db.get(User, auth_user.id)
    if not user or not user.is_active:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User not found or inactive")
    return user


def require_role(allowed_roles: Iterable[str]):
    """FastAPI dependency factory enforcing RBAC role membership."""
    allowed = set(allowed_roles)

    async def _checker(user: AuthContext = Depends(get_current_user)) -> AuthContext:
        if (user.role or "viewer") not in allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{user.role}' is not authorized. Required: {sorted(allowed)}",
            )
        return user

    return _checker


def resolve_actor_identity(user: Optional[AuthContext], *, default_actor: str = "local-workspace") -> str:
    """Always derive governance/audit actor from verified server-side auth identity."""
    if user is not None:
        return (user.email or user.id or default_actor).strip()
    return default_actor


def enforce_project_access(
    project: Optional[Project],
    user: Optional[AuthContext],
    *,
    require_write: bool = False,
    allowed_roles: Optional[Iterable[str]] = None,
) -> None:
    """
    Enforce multi-tenant organization isolation and optional RBAC role checks on a Project.
    - Organization projects (project.org_id is not None) strictly require an authenticated user in the same org.
    - Unowned projects (project.org_id is None) are isolated from organization users and disallowed for anonymous callers in production.
    """
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found")

    if project.org_id is not None:
        if user is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required to access organization project",
            )
        if user.org_id != project.org_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied: project belongs to another organization",
            )
    else:
        if user is None:
            if settings.is_production or settings.REQUIRE_AUTH:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Authentication required to access project",
                )
        else:
            if user.org_id is not None:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Access denied: organization accounts cannot access unowned projects",
                )
            if settings.is_production and project.owner_id and project.owner_id != user.id:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Access denied: project belongs to another owner",
                )

    if user is not None:
        role = user.role or "viewer"
        if allowed_roles is not None and role not in set(allowed_roles):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{role}' cannot perform this action. Required: {sorted(set(allowed_roles))}",
            )
        if require_write and role == "viewer":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Viewer role is read-only",
            )


async def resolve_deployment_or_user(
    request: Request,
    db: AsyncSession,
) -> tuple[Optional[AuthContext], Optional[Any]]:
    """
    Resolve either a deployment-scoped Bearer key (`sec_live_...`) or a user JWT / `asg_` key.
    Ensures edge/SDK endpoints work seamlessly under both local dev and REQUIRE_AUTH=True.
    """
    from models.orm_models import Deployment

    auth_header = request.headers.get("Authorization") or ""
    raw_token = ""
    if auth_header.lower().startswith("bearer "):
        raw_token = auth_header.split(" ", 1)[1].strip()
    elif request.headers.get("X-API-Key"):
        raw_token = (request.headers.get("X-API-Key") or "").strip()

    if raw_token.startswith("sec_live_"):
        res = await db.execute(select(Deployment).where(Deployment.api_key == raw_token))
        dep = res.scalar_one_or_none()
        if not dep:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid deployment API key")
        return None, dep

    user = await get_optional_user(request, db)
    return user, None

