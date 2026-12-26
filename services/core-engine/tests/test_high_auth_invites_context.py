import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from datetime import timedelta
import pytest
from sqlalchemy import select

from helpers import isolated_app_client
from models.orm_models import OrgInvitation, OrgMembership, User, utc_now
from services import auth_service


@pytest.fixture()
def isolated_env(monkeypatch):
    with isolated_app_client(monkeypatch, prefix="autosage_auth02_03_") as env:
        yield env


def test_org_invitation_security_and_hashed_keys(isolated_env):
    """AUTH-02: No password assignment, no forced membership, hashed tokens/keys, single-use & expiry, no cross-org leak."""
    client, _, session_factory, _ = isolated_env

    # Provision Org Alpha and Org Beta admins
    org_a = client.post(
        "/api/v1/auth/register",
        json={"email": "alice@alpha.io", "password": "Password123!", "name": "Alice SecretName", "org_name": "Org Alpha"},
    ).json()
    org_b = client.post(
        "/api/v1/auth/register",
        json={"email": "bob@beta.io", "password": "Password123!", "name": "Bob Admin", "org_name": "Org Beta"},
    ).json()
    hdr_a = {"Authorization": f"Bearer {org_a['access_token']}"}
    hdr_b = {"Authorization": f"Bearer {org_b['access_token']}"}

    # 1. Direct password assignment on /orgs/invite MUST be rejected
    bad_pw_inv = client.post(
        "/api/v1/auth/orgs/invite",
        headers=hdr_a,
        json={"email": "newbie@alpha.io", "password": "AttackerPassword123!", "role": "analyst"},
    )
    assert bad_pw_inv.status_code == 422

    # 2. Invite brand-new user cleanly: no User or OrgMembership exists until acceptance
    inv_new = client.post(
        "/api/v1/auth/orgs/invite",
        headers=hdr_a,
        json={"email": "newbie@alpha.io", "role": "data_scientist"},
    )
    assert inv_new.status_code == 200, inv_new.text
    inv_body = inv_new.json()
    raw_token = inv_body["invite_token"]
    assert raw_token.startswith("inv_")
    assert inv_body["email_delivered"] is False

    async def _check_pre_accept():
        async with session_factory() as db:
            u = (await db.execute(select(User).where(User.email == "newbie@alpha.io"))).scalar_one_or_none()
            assert u is None
            inv_row = await db.get(OrgInvitation, inv_body["invitation_id"])
            assert inv_row is not None
            assert inv_row.token_hash.startswith("sha256:")
            assert inv_row.token_hash != raw_token
            assert inv_row.status == "pending"

    asyncio.run(_check_pre_accept())

    # Accepting without password for a brand-new user fails with 422
    no_pw = client.post("/api/v1/auth/orgs/invitations/accept", json={"token": raw_token})
    assert no_pw.status_code == 422

    # Valid acceptance creates user with hashed API key and one-time raw key response
    accepted = client.post(
        "/api/v1/auth/orgs/invitations/accept",
        json={"token": raw_token, "password": "MyOwnStrongPassword123!", "name": "Newbie DS"},
    )
    assert accepted.status_code == 200, accepted.text
    acc_body = accepted.json()
    new_api_key = acc_body["api_key"]
    assert new_api_key.startswith("asg_")
    assert acc_body["role"] == "data_scientist"
    assert acc_body["org_id"] == org_a["org_id"]

    # Replay MUST fail
    replay = client.post(
        "/api/v1/auth/orgs/invitations/accept",
        json={"token": raw_token, "password": "MyOwnStrongPassword123!"},
    )
    assert replay.status_code == 400

    # Verify DB never holds plaintext personal API key
    async def _check_hashed_key():
        async with session_factory() as db:
            u = (await db.execute(select(User).where(User.email == "newbie@alpha.io"))).scalar_one()
            assert u.api_key is not None
            assert u.api_key.startswith("sha256:")
            assert u.api_key != new_api_key

    asyncio.run(_check_hashed_key())
    assert client.get("/api/v1/auth/me", headers={"X-API-Key": new_api_key}).json()["api_key"] is None

    # 3. Invite existing external user (Alice from Org Alpha into Org Beta)
    # Response MUST NOT leak Alice's user_id, name, or memberships
    inv_ext = client.post(
        "/api/v1/auth/orgs/invite",
        headers=hdr_b,
        json={"email": "alice@alpha.io", "role": "analyst"},
    )
    assert inv_ext.status_code == 200, inv_ext.text
    ext_json = inv_ext.json()
    assert "user_id" not in str(ext_json)
    assert "Alice SecretName" not in str(ext_json)
    alice_token_for_b = ext_json["invite_token"]

    # Forced membership check: Alice is NOT in Org Beta yet
    alice_orgs_before = client.get("/api/v1/auth/orgs", headers=hdr_a).json()
    assert all(o["id"] != org_b["org_id"] for o in alice_orgs_before)

    # Unauthenticated acceptance for existing user MUST fail (401)
    assert client.post("/api/v1/auth/orgs/invitations/accept", json={"token": alice_token_for_b}).status_code == 401
    # Wrong authenticated user (Bob) accepting Alice's invite MUST fail (403)
    assert client.post(
        "/api/v1/auth/orgs/invitations/accept",
        headers=hdr_b,
        json={"token": alice_token_for_b},
    ).status_code == 403

    # Alice explicitly accepts with her own token -> membership activated
    alice_accept = client.post(
        "/api/v1/auth/orgs/invitations/accept",
        headers=hdr_a,
        json={"token": alice_token_for_b},
    )
    assert alice_accept.status_code == 200, alice_accept.text
    assert alice_accept.json()["api_key"] is None

    # /orgs/switch MUST NEVER expose api_key plaintext or hash
    switched = client.post(
        "/api/v1/auth/orgs/switch",
        headers=hdr_a,
        json={"org_id": org_b["org_id"]},
    )
    assert switched.status_code == 200, switched.text
    assert switched.json()["api_key"] is None
    assert switched.json()["org_id"] == org_b["org_id"]
    assert switched.json()["role"] == "analyst"

    # 4. Expired invitation MUST be rejected (410)
    inv_exp = client.post(
        "/api/v1/auth/orgs/invite",
        headers=hdr_a,
        json={"email": "late@alpha.io", "role": "viewer"},
    ).json()

    async def _expire():
        async with session_factory() as db:
            row = await db.get(OrgInvitation, inv_exp["invitation_id"])
            row.expires_at = utc_now() - timedelta(minutes=5)
            await db.commit()

    asyncio.run(_expire())
    assert client.post(
        "/api/v1/auth/orgs/invitations/accept",
        json={"token": inv_exp["invite_token"], "password": "Password123!"},
    ).status_code == 410


def test_immutable_auth_context_and_parallel_org_isolation(isolated_env):
    """AUTH-03: Parallel Org A and Org B JWT requests never mutate DB User.org_id/role or affect API keys."""
    ctx = auth_service.AuthContext(
        id="u1",
        email="u@example.com",
        name="U",
        org_id="org-1",
        role="admin",
    )
    with pytest.raises((FrozenInstanceError, AttributeError)):
        ctx.org_id = "org-2"  # type: ignore[misc]

    client, _, session_factory, _ = isolated_env

    # Register Alice (Org A admin) and Bob (Org B admin)
    alice = client.post(
        "/api/v1/auth/register",
        json={"email": "alice@a.io", "password": "Password123!", "org_name": "Org A"},
    ).json()
    bob = client.post(
        "/api/v1/auth/register",
        json={"email": "bob@b.io", "password": "Password123!", "org_name": "Org B"},
    ).json()
    alice_api_key = alice["api_key"]
    org_a_id = alice["org_id"]
    org_b_id = bob["org_id"]

    # Bob invites Alice as viewer into Org B; Alice accepts
    inv = client.post(
        "/api/v1/auth/orgs/invite",
        headers={"Authorization": f"Bearer {bob['access_token']}"},
        json={"email": "alice@a.io", "role": "viewer"},
    ).json()
    client.post(
        "/api/v1/auth/orgs/invitations/accept",
        headers={"Authorization": f"Bearer {alice['access_token']}"},
        json={"token": inv["invite_token"]},
    )

    # Craft Org-B-scoped JWT for Alice (WITHOUT switching her default DB org_id)
    alice_org_b_jwt = auth_service.create_access_token(
        user_id=alice["user_id"],
        email="alice@a.io",
        org_id=org_b_id,
        role="viewer",
    )
    alice_org_a_jwt = alice["access_token"]

    def _call_me_org_a(_):
        res = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {alice_org_a_jwt}"})
        assert res.status_code == 200
        return res.json()

    def _call_me_org_b(_):
        res = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {alice_org_b_jwt}"})
        assert res.status_code == 200
        return res.json()

    with ThreadPoolExecutor(max_workers=6) as pool:
        futs_a = [pool.submit(_call_me_org_a, i) for i in range(10)]
        futs_b = [pool.submit(_call_me_org_b, i) for i in range(10)]
        results_a = [f.result() for f in futs_a]
        results_b = [f.result() for f in futs_b]

    assert all(r["org_id"] == org_a_id and r["role"] == "admin" for r in results_a)
    assert all(r["org_id"] == org_b_id and r["role"] == "viewer" for r in results_b)

    # Persistent User row MUST STILL point to Org A / admin, and personal API key MUST still resolve to Org A / admin
    me_key = client.get("/api/v1/auth/me", headers={"X-API-Key": alice_api_key}).json()
    assert me_key["org_id"] == org_a_id
    assert me_key["role"] == "admin"

    async def _verify_db_unchanged():
        async with session_factory() as db:
            u = await db.get(User, alice["user_id"])
            assert u.org_id == org_a_id
            assert u.role == "admin"

    asyncio.run(_verify_db_unchanged())

    # Viewer role in Org B JWT cannot create a project in Org B (must return 403)
    assert client.post(
        "/api/v1/projects",
        headers={"Authorization": f"Bearer {alice_org_b_jwt}"},
        json={"name": "Blocked Viewer Project"},
    ).status_code == 403

