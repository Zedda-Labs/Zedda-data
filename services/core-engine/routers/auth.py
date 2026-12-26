"""
AutoSage Core Engine — Auth, Organizations, RBAC & Personal API Keys Router (Task 3.1)
"""

from datetime import timedelta
import re
import uuid
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from config import settings
from database import get_db
from models.orm_models import (
    Organization,
    OrgInvitation,
    OrgMembership,
    OrgSubscription,
    User,
    utc_now,
)
from schemas import (
    LogoutRequest,
    OrgInviteAcceptRequest,
    OrgInviteRequest,
    OrgSwitchRequest,
    RefreshTokenRequest,
    TokenResponse,
    UserLoginRequest,
    UserMeResponse,
    UserRegisterRequest,
)
from services import auth_service, quota_service, rate_limit_service

router = APIRouter(prefix="/api/v1/auth", tags=["Auth & Organizations"])

REFRESH_COOKIE_NAME = "autosage_refresh_token"
ACCESS_COOKIE_NAME = "autosage_access_token"


def _set_auth_cookies(response: Response, access_token: str, refresh_token: str) -> None:
    response.set_cookie(
        key=ACCESS_COOKIE_NAME,
        value=access_token,
        httponly=True,
        secure=settings.is_production,
        samesite="lax",
        max_age=max(60, int(settings.JWT_EXPIRE_MINUTES) * 60),
        path="/",
    )
    response.set_cookie(
        key=REFRESH_COOKIE_NAME,
        value=refresh_token,
        httponly=True,
        secure=settings.is_production,
        samesite="lax",
        max_age=max(3600, int(settings.JWT_REFRESH_EXPIRE_DAYS) * 86400),
        path="/api/v1/auth",
    )


def _clear_auth_cookies(response: Response) -> None:
    response.delete_cookie(key=ACCESS_COOKIE_NAME, path="/")
    response.delete_cookie(key=REFRESH_COOKIE_NAME, path="/api/v1/auth")


def _slugify(name: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "org"
    return f"{base}-{uuid.uuid4().hex[:6]}"


@router.post("/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
async def register(request: UserRegisterRequest, response: Response, db: AsyncSession = Depends(get_db)):
    """Register a new user and provision their Organization + Free tier subscription without email enumeration."""
    existing = (await db.execute(select(User).where(User.email == request.email.lower()))).scalar_one_or_none()
    if existing:
        # Constant-time dummy bcrypt work prevents timing side-channels; generic message prevents enumeration
        auth_service.hash_password(request.password)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unable to complete registration. Verify your details or sign in if you already have an account.",
        )

    await quota_service.ensure_default_plans(db)

    org_name = (request.org_name or "").strip() or f"{(request.name or request.email.split('@')[0]).strip()} Workspace"
    org_id = str(uuid.uuid4())
    user_id = str(uuid.uuid4())
    api_key = auth_service.generate_personal_api_key()
    role = request.role if request.role in auth_service.ALL_ROLES else "admin"

    org = Organization(
        id=org_id,
        name=org_name,
        slug=_slugify(org_name),
        plan_tier="free",
        owner_id=user_id,
        created_at=utc_now(),
    )
    user = User(
        id=user_id,
        email=request.email.lower(),
        name=(request.name or request.email.split("@")[0]).strip(),
        hashed_password=auth_service.hash_password(request.password),
        role=role,
        api_key=auth_service.hash_personal_api_key(api_key),
        org_id=org_id,
        is_active=True,
        created_at=utc_now(),
        updated_at=utc_now(),
    )
    membership = OrgMembership(
        id=str(uuid.uuid4()),
        user_id=user_id,
        org_id=org_id,
        role=role,
        created_at=utc_now(),
    )
    subscription = OrgSubscription(
        id=str(uuid.uuid4()),
        org_id=org_id,
        plan_id="free",
        status="active",
        billing_provider="manual",
    )

    db.add_all([org, user, membership, subscription])
    await db.flush()

    token, refresh_token, _ = await auth_service.issue_auth_session(
        db,
        user_id=user.id,
        email=user.email,
        org_id=org.id,
        role=user.role,
    )
    _set_auth_cookies(response, token, refresh_token)
    return TokenResponse(
        access_token=token,
        refresh_token=refresh_token,
        expires_in=int(settings.JWT_EXPIRE_MINUTES) * 60,
        user_id=user.id,
        email=user.email,
        name=user.name,
        role=user.role,
        org_id=org.id,
        org_name=org.name,
        api_key=api_key,
        plan_tier=org.plan_tier,
    )


@router.post("/login", response_model=TokenResponse)
async def login(request: UserLoginRequest, raw_request: Request, response: Response, db: AsyncSession = Depends(get_db)):
    """Authenticate with email + password and issue a short-lived signed JWT + rotated refresh token."""
    retry_after = rate_limit_service.check_login_failure_throttle(raw_request, request.email)
    if retry_after is not None:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many failed login attempts. Please try again later.",
            headers={"Retry-After": str(retry_after)},
        )

    user = (await db.execute(select(User).where(User.email == request.email.lower()))).scalar_one_or_none()
    if not user or not auth_service.verify_password(request.password, user.hashed_password):
        rate_limit_service.record_login_failure(raw_request, request.email)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password")
    if not user.is_active:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="User account is disabled")

    rate_limit_service.clear_login_failures(raw_request, request.email)
    org = await db.get(Organization, user.org_id) if user.org_id else None
    plan = await quota_service.get_org_plan(db, org.id) if org else None
    token, refresh_token, _ = await auth_service.issue_auth_session(
        db,
        user_id=user.id,
        email=user.email,
        org_id=user.org_id,
        role=user.role or "admin",
    )
    _set_auth_cookies(response, token, refresh_token)
    return TokenResponse(
        access_token=token,
        refresh_token=refresh_token,
        expires_in=int(settings.JWT_EXPIRE_MINUTES) * 60,
        user_id=user.id,
        email=user.email,
        name=user.name,
        role=user.role or "admin",
        org_id=user.org_id,
        org_name=org.name if org else None,
        api_key=None,
        plan_tier=plan.id if plan else "free",
    )


@router.post("/refresh", response_model=TokenResponse)
async def refresh_session(
    raw_request: Request,
    response: Response,
    request: Optional[RefreshTokenRequest] = None,
    db: AsyncSession = Depends(get_db),
):
    """Exchange a valid refresh token (JSON body or HttpOnly cookie) for a rotated access/refresh token pair."""
    raw_refresh = (request.refresh_token if request and request.refresh_token else None) or raw_request.cookies.get(
        REFRESH_COOKIE_NAME
    )
    if not raw_refresh:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing refresh token")

    user, active_org_id, active_role, new_access, new_refresh = await auth_service.rotate_refresh_session(
        db, raw_refresh
    )
    org = await db.get(Organization, active_org_id) if active_org_id else None
    plan = await quota_service.get_org_plan(db, org.id) if org else None
    _set_auth_cookies(response, new_access, new_refresh)
    return TokenResponse(
        access_token=new_access,
        refresh_token=new_refresh,
        expires_in=int(settings.JWT_EXPIRE_MINUTES) * 60,
        user_id=user.id,
        email=user.email,
        name=user.name,
        role=active_role,
        org_id=active_org_id,
        org_name=org.name if org else None,
        api_key=None,
        plan_tier=plan.id if plan else "free",
    )


@router.post("/logout", response_model=dict)
async def logout(
    raw_request: Request,
    response: Response,
    request: Optional[LogoutRequest] = None,
    db: AsyncSession = Depends(get_db),
):
    """Revoke the caller's active JWT (by jti) and refresh session, clearing HttpOnly auth cookies."""
    access_jti = None
    user_id = None
    token = auth_service._extract_user_credential(raw_request)
    if token and not token.startswith("asg_"):
        try:
            payload = auth_service.decode_access_token(token)
            access_jti = payload.get("jti")
            user_id = payload.get("sub")
        except HTTPException:
            pass

    raw_refresh = (request.refresh_token if request and request.refresh_token else None) or raw_request.cookies.get(
        REFRESH_COOKIE_NAME
    )
    await auth_service.revoke_token_and_session(
        db,
        access_jti=access_jti,
        raw_refresh_token=raw_refresh,
        user_id=user_id,
    )
    _clear_auth_cookies(response)
    return {"logged_out": True}


@router.get("/me", response_model=UserMeResponse)
async def get_me(
    user: auth_service.AuthContext = Depends(auth_service.get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Return current authenticated user, active organization, memberships, and plan tier."""
    org = await db.get(Organization, user.org_id) if user.org_id else None
    plan = await quota_service.get_org_plan(db, org.id) if org else None

    mem_rows = (
        await db.execute(select(OrgMembership).where(OrgMembership.user_id == user.id))
    ).scalars().all()
    orgs = []
    for m in mem_rows:
        o = await db.get(Organization, m.org_id)
        if o:
            orgs.append({
                "id": o.id,
                "name": o.name,
                "slug": o.slug,
                "role": m.role,
                "plan_tier": o.plan_tier,
                "active": o.id == user.org_id,
            })

    return UserMeResponse(
        user_id=user.id,
        email=user.email,
        name=user.name,
        role=user.role or "admin",
        org_id=user.org_id,
        org_name=org.name if org else None,
        plan_tier=plan.id if plan else "free",
        api_key=None,
        organizations=orgs,
    )


@router.post("/api-key/rotate", response_model=dict)
async def rotate_personal_api_key(
    user: auth_service.AuthContext = Depends(auth_service.get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Rotate personal API key (`asg_...`), immediately revoking the previous key."""
    db_user = await auth_service.get_persistent_user(db, user)
    new_key = auth_service.generate_personal_api_key()
    db_user.api_key = auth_service.hash_personal_api_key(new_key)
    db_user.updated_at = utc_now()
    await db.flush()
    return {"api_key": new_key, "user_id": db_user.id}


@router.get("/orgs", response_model=list)
async def list_user_orgs(
    user: auth_service.AuthContext = Depends(auth_service.get_current_user),
    db: AsyncSession = Depends(get_db),
):
    mem_rows = (
        await db.execute(select(OrgMembership).where(OrgMembership.user_id == user.id))
    ).scalars().all()
    out = []
    for m in mem_rows:
        o = await db.get(Organization, m.org_id)
        if o:
            out.append({
                "id": o.id,
                "name": o.name,
                "slug": o.slug,
                "role": m.role,
                "plan_tier": o.plan_tier,
                "active": o.id == user.org_id,
            })
    return out


@router.post("/orgs/invite", response_model=dict)
async def invite_org_member(
    request: OrgInviteRequest,
    user: auth_service.AuthContext = Depends(auth_service.require_role(["admin"])),
    db: AsyncSession = Depends(get_db),
):
    """Create a single-use, time-limited invitation for the active organization.

    Does not create user credentials, set invitee passwords, activate memberships
    without consent, or leak cross-organization user account metadata.
    """
    if not user.org_id:
        raise HTTPException(status_code=400, detail="User is not attached to an organization")
    org = await db.get(Organization, user.org_id)
    if not org:
        raise HTTPException(status_code=404, detail="Active organization not found")

    email = request.email.lower()
    existing_member = (
        await db.execute(
            select(OrgMembership)
            .join(User, User.id == OrgMembership.user_id)
            .where(User.email == email)
            .where(OrgMembership.org_id == org.id)
        )
    ).scalar_one_or_none()
    if existing_member:
        raise HTTPException(status_code=409, detail="User is already a member of this organization")

    # Revoke prior unaccepted invitations for the same email/org so only latest token is active
    prior_invites = (
        await db.execute(
            select(OrgInvitation)
            .where(OrgInvitation.org_id == org.id)
            .where(OrgInvitation.email == email)
            .where(OrgInvitation.status == "pending")
        )
    ).scalars().all()
    for prev in prior_invites:
        prev.status = "revoked"

    raw_token = auth_service.generate_invitation_token()
    expires_at = utc_now() + timedelta(hours=request.expires_in_hours)
    inv = OrgInvitation(
        id=str(uuid.uuid4()),
        org_id=org.id,
        email=email,
        invited_name=(request.name or "").strip() or None,
        role=request.role,
        invited_by_user_id=user.id,
        token_hash=auth_service.hash_invitation_token(raw_token),
        status="pending",
        expires_at=expires_at,
        created_at=utc_now(),
    )
    db.add(inv)
    await db.flush()

    return {
        "invitation_id": inv.id,
        "org_id": org.id,
        "org_name": org.name,
        "email": email,
        "role": request.role,
        "status": inv.status,
        "expires_at": expires_at.isoformat() + "Z",
        "email_delivered": False,
        "delivery_status": "manual_token_required",
        "invite_token": raw_token,
    }


@router.get("/orgs/invitations", response_model=list)
async def list_org_invitations(
    user: auth_service.AuthContext = Depends(auth_service.require_role(["admin"])),
    db: AsyncSession = Depends(get_db),
):
    """List pending and historical invitations for the admin's active organization."""
    if not user.org_id:
        raise HTTPException(status_code=400, detail="User is not attached to an organization")
    rows = (
        await db.execute(
            select(OrgInvitation)
            .where(OrgInvitation.org_id == user.org_id)
            .order_by(OrgInvitation.created_at.desc())
        )
    ).scalars().all()
    return [
        {
            "invitation_id": r.id,
            "org_id": r.org_id,
            "email": r.email,
            "role": r.role,
            "status": r.status,
            "expires_at": r.expires_at.isoformat() + "Z",
            "created_at": r.created_at.isoformat() + "Z" if r.created_at else None,
        }
        for r in rows
    ]


@router.post("/orgs/invitations/accept", response_model=TokenResponse)
async def accept_org_invitation(
    request: OrgInviteAcceptRequest,
    response: Response,
    auth_user: Optional[auth_service.AuthContext] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """Explicitly accept a pending single-use organization invitation token."""
    token_hash = auth_service.hash_invitation_token(request.token)
    inv = (
        await db.execute(select(OrgInvitation).where(OrgInvitation.token_hash == token_hash))
    ).scalar_one_or_none()
    if not inv:
        raise HTTPException(status_code=404, detail="Invalid organization invitation token")
    if inv.status != "pending":
        raise HTTPException(status_code=400, detail=f"Invitation cannot be accepted (status={inv.status})")
    if inv.expires_at < utc_now():
        raise HTTPException(status_code=410, detail="Invitation token has expired")

    org = await db.get(Organization, inv.org_id)
    if not org:
        raise HTTPException(status_code=404, detail="Target organization no longer exists")

    target_email = inv.email.lower()
    existing_user = (await db.execute(select(User).where(User.email == target_email))).scalar_one_or_none()
    one_time_api_key: Optional[str] = None

    if existing_user:
        if not existing_user.is_active:
            raise HTTPException(status_code=403, detail="Invited account is disabled")
        if auth_user is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required to accept invitation for existing account",
            )
        if auth_user.id != existing_user.id or auth_user.email.lower() != target_email:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invitation email does not match the authenticated account",
            )
        db_user = existing_user
    else:
        if auth_user is not None and auth_user.email.lower() != target_email:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invitation email does not match the authenticated account",
            )
        if not request.password or len(request.password) < 8:
            raise HTTPException(
                status_code=422,
                detail="A password (minimum 8 characters) is required to activate a new invited account",
            )
        one_time_api_key = auth_service.generate_personal_api_key()
        db_user = User(
            id=str(uuid.uuid4()),
            email=target_email,
            name=(request.name or inv.invited_name or target_email.split("@")[0]).strip(),
            hashed_password=auth_service.hash_password(request.password),
            role=inv.role,
            api_key=auth_service.hash_personal_api_key(one_time_api_key),
            org_id=org.id,
            is_active=True,
            created_at=utc_now(),
            updated_at=utc_now(),
        )
        db.add(db_user)
        await db.flush()

    existing_mem = (
        await db.execute(
            select(OrgMembership)
            .where(OrgMembership.user_id == db_user.id)
            .where(OrgMembership.org_id == org.id)
        )
    ).scalar_one_or_none()
    if existing_mem:
        existing_mem.role = inv.role
    else:
        db.add(
            OrgMembership(
                id=str(uuid.uuid4()),
                user_id=db_user.id,
                org_id=org.id,
                role=inv.role,
                created_at=utc_now(),
            )
        )

    inv.status = "accepted"
    inv.accepted_at = utc_now()
    await db.flush()

    plan = await quota_service.get_org_plan(db, org.id)
    token, refresh_token, _ = await auth_service.issue_auth_session(
        db,
        user_id=db_user.id,
        email=db_user.email,
        org_id=org.id,
        role=inv.role,
    )
    _set_auth_cookies(response, token, refresh_token)
    return TokenResponse(
        access_token=token,
        refresh_token=refresh_token,
        expires_in=int(settings.JWT_EXPIRE_MINUTES) * 60,
        user_id=db_user.id,
        email=db_user.email,
        name=db_user.name,
        role=inv.role,
        org_id=org.id,
        org_name=org.name,
        api_key=one_time_api_key,
        plan_tier=plan.id,
    )


@router.post("/orgs/switch", response_model=TokenResponse)
async def switch_organization(
    request: OrgSwitchRequest,
    response: Response,
    user: auth_service.AuthContext = Depends(auth_service.get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Switch active organization context and issue a new JWT reflecting the org's RBAC role."""
    db_user = await auth_service.get_persistent_user(db, user)
    mem = (
        await db.execute(
            select(OrgMembership)
            .where(OrgMembership.user_id == db_user.id)
            .where(OrgMembership.org_id == request.org_id)
        )
    ).scalar_one_or_none()
    if not mem:
        raise HTTPException(status_code=403, detail="You are not a member of the target organization")

    org = await db.get(Organization, request.org_id)
    if not org:
        raise HTTPException(status_code=404, detail="Organization not found")

    db_user.org_id = org.id
    db_user.role = mem.role
    db_user.updated_at = utc_now()
    await db.flush()

    plan = await quota_service.get_org_plan(db, org.id)
    token, refresh_token, _ = await auth_service.issue_auth_session(
        db,
        user_id=db_user.id,
        email=db_user.email,
        org_id=org.id,
        role=mem.role,
    )
    _set_auth_cookies(response, token, refresh_token)
    return TokenResponse(
        access_token=token,
        refresh_token=refresh_token,
        expires_in=int(settings.JWT_EXPIRE_MINUTES) * 60,
        user_id=db_user.id,
        email=db_user.email,
        name=db_user.name,
        role=mem.role,
        org_id=org.id,
        org_name=org.name,
        api_key=None,
        plan_tier=plan.id,
    )

