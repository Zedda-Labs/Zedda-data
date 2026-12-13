"""
AutoSage Core Engine — Auth, Organizations, RBAC & Personal API Keys Router (Task 3.1)
"""

import re
import uuid
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from database import get_db
from models.orm_models import Organization, OrgMembership, OrgSubscription, User, utc_now
from schemas import (
    OrgInviteRequest,
    OrgSwitchRequest,
    TokenResponse,
    UserLoginRequest,
    UserMeResponse,
    UserRegisterRequest,
)
from services import auth_service, quota_service

router = APIRouter(prefix="/api/v1/auth", tags=["Auth & Organizations"])


def _slugify(name: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "org"
    return f"{base}-{uuid.uuid4().hex[:6]}"


@router.post("/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
async def register(request: UserRegisterRequest, db: AsyncSession = Depends(get_db)):
    """Register a new user and provision their Organization + Free tier subscription."""
    existing = (await db.execute(select(User).where(User.email == request.email.lower()))).scalar_one_or_none()
    if existing:
        raise HTTPException(status_code=409, detail="An account with this email already exists")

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

    token = auth_service.create_access_token(
        user_id=user.id,
        email=user.email,
        org_id=org.id,
        role=user.role,
    )
    return TokenResponse(
        access_token=token,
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
async def login(request: UserLoginRequest, db: AsyncSession = Depends(get_db)):
    """Authenticate with email + password and issue a signed JWT."""
    user = (await db.execute(select(User).where(User.email == request.email.lower()))).scalar_one_or_none()
    if not user or not auth_service.verify_password(request.password, user.hashed_password):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password")
    if not user.is_active:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="User account is disabled")

    org = await db.get(Organization, user.org_id) if user.org_id else None
    plan = await quota_service.get_org_plan(db, org.id) if org else None
    token = auth_service.create_access_token(
        user_id=user.id,
        email=user.email,
        org_id=user.org_id,
        role=user.role or "admin",
    )
    return TokenResponse(
        access_token=token,
        user_id=user.id,
        email=user.email,
        name=user.name,
        role=user.role or "admin",
        org_id=user.org_id,
        org_name=org.name if org else None,
        api_key=None if (user.api_key or "").startswith("sha256:") else user.api_key,
        plan_tier=plan.id if plan else "free",
    )


@router.get("/me", response_model=UserMeResponse)
async def get_me(
    user: User = Depends(auth_service.get_current_user),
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
        api_key=None if (user.api_key or "").startswith("sha256:") else user.api_key,
        organizations=orgs,
    )


@router.post("/api-key/rotate", response_model=dict)
async def rotate_personal_api_key(
    user: User = Depends(auth_service.get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Rotate personal API key (`asg_...`), immediately revoking the previous key."""
    new_key = auth_service.generate_personal_api_key()
    user.api_key = auth_service.hash_personal_api_key(new_key)
    user.updated_at = utc_now()
    await db.flush()
    return {"api_key": new_key, "user_id": user.id}


@router.get("/orgs", response_model=list)
async def list_user_orgs(
    user: User = Depends(auth_service.get_current_user),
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
    user: User = Depends(auth_service.require_role(["admin"])),
    db: AsyncSession = Depends(get_db),
):
    """Invite or add a user to the admin's active organization with an explicit RBAC role."""
    if not user.org_id:
        raise HTTPException(status_code=400, detail="User is not attached to an organization")
    org = await db.get(Organization, user.org_id)
    if not org:
        raise HTTPException(status_code=404, detail="Active organization not found")

    email = request.email.lower()
    target_user = (await db.execute(select(User).where(User.email == email))).scalar_one_or_none()
    if not target_user:
        target_user = User(
            id=str(uuid.uuid4()),
            email=email,
            name=(request.name or email.split("@")[0]).strip(),
            hashed_password=auth_service.hash_password(request.password or uuid.uuid4().hex),
            role=request.role,
            api_key=auth_service.generate_personal_api_key(),
            org_id=org.id,
            is_active=True,
            created_at=utc_now(),
            updated_at=utc_now(),
        )
        db.add(target_user)
        await db.flush()

    existing_mem = (
        await db.execute(
            select(OrgMembership)
            .where(OrgMembership.user_id == target_user.id)
            .where(OrgMembership.org_id == org.id)
        )
    ).scalar_one_or_none()
    if existing_mem:
        existing_mem.role = request.role
    else:
        db.add(
            OrgMembership(
                id=str(uuid.uuid4()),
                user_id=target_user.id,
                org_id=org.id,
                role=request.role,
                created_at=utc_now(),
            )
        )
    await db.flush()

    return {
        "org_id": org.id,
        "org_name": org.name,
        "member": {
            "user_id": target_user.id,
            "email": target_user.email,
            "name": target_user.name,
            "role": request.role,
        },
    }


@router.post("/orgs/switch", response_model=TokenResponse)
async def switch_organization(
    request: OrgSwitchRequest,
    user: User = Depends(auth_service.get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Switch active organization context and issue a new JWT reflecting the org's RBAC role."""
    mem = (
        await db.execute(
            select(OrgMembership)
            .where(OrgMembership.user_id == user.id)
            .where(OrgMembership.org_id == request.org_id)
        )
    ).scalar_one_or_none()
    if not mem:
        raise HTTPException(status_code=403, detail="You are not a member of the target organization")

    org = await db.get(Organization, request.org_id)
    if not org:
        raise HTTPException(status_code=404, detail="Organization not found")

    user.org_id = org.id
    user.role = mem.role
    user.updated_at = utc_now()
    await db.flush()

    plan = await quota_service.get_org_plan(db, org.id)
    token = auth_service.create_access_token(
        user_id=user.id,
        email=user.email,
        org_id=org.id,
        role=mem.role,
    )
    return TokenResponse(
        access_token=token,
        user_id=user.id,
        email=user.email,
        name=user.name,
        role=mem.role,
        org_id=org.id,
        org_name=org.name,
        api_key=user.api_key,
        plan_tier=plan.id,
    )

