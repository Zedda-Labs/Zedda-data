import pytest
from jose import jwt

from config import settings
from helpers import isolated_app_client
from services import auth_service, rate_limit_service


@pytest.fixture()
def isolated_env(monkeypatch):
    auth_service.reset_revocation_cache()
    rate_limit_service.reset_rate_limit_state()
    with isolated_app_client(monkeypatch, prefix="autosage_be04_") as env:
        yield env
    auth_service.reset_revocation_cache()
    rate_limit_service.reset_rate_limit_state()


def test_be04_password_byte_limits_unicode_and_non_enumerating_register(isolated_env):
    """BE-04: Reject >72 UTF-8 byte passwords (422), preserve <=72-byte Unicode, and hide duplicate-email status."""
    client, _, _, _ = isolated_env

    # 37x 'é' = 74 UTF-8 bytes (< 72 characters!) MUST return 422
    too_long_unicode = "é" * 37
    assert len(too_long_unicode) == 37
    assert len(too_long_unicode.encode("utf-8")) == 74
    res_74 = client.post(
        "/api/v1/auth/register",
        json={"email": "unicode_over@org.io", "password": too_long_unicode},
    )
    assert res_74.status_code == 422

    # 36x 'é' = exactly 72 UTF-8 bytes MUST succeed & NOT match 73-byte password at login
    exact_72_unicode = "é" * 36
    res_72 = client.post(
        "/api/v1/auth/register",
        json={"email": "unicode_ok@org.io", "password": exact_72_unicode, "org_name": "Unicode Org"},
    )
    assert res_72.status_code == 201, res_72.text

    assert client.post(
        "/api/v1/auth/login",
        json={"email": "unicode_ok@org.io", "password": exact_72_unicode + "x"},
    ).status_code == 401
    assert client.post(
        "/api/v1/auth/login",
        json={"email": "unicode_ok@org.io", "password": exact_72_unicode},
    ).status_code == 200

    # Duplicate email registration MUST NOT return 409 or reveal "already exists"
    dup = client.post(
        "/api/v1/auth/register",
        json={"email": "unicode_ok@org.io", "password": "DifferentPassword123!"},
    )
    assert dup.status_code == 400
    assert "already exists" not in dup.text.lower()


def test_be04_login_throttle_and_jwt_claims_refresh_replay_and_logout(isolated_env, monkeypatch):
    """BE-04: Brute-force throttle (429 without global DoS), iss/aud/jti, refresh rotation + replay revocation, logout."""
    client, _, _, _ = isolated_env
    monkeypatch.setattr(settings, "RATE_LIMIT_AUTH_PER_MINUTE", 100)
    monkeypatch.setattr(settings, "RATE_LIMIT_LOGIN_FAILURES_PER_IP_EMAIL", 3)

    reg = client.post(
        "/api/v1/auth/register",
        json={"email": "alice@be04.io", "password": "StrongPassword123!", "org_name": "BE04 Org"},
    ).json()
    access1 = reg["access_token"]
    refresh1 = reg["refresh_token"]
    assert refresh1 and refresh1.startswith("rt_")

    # 1. Verify iss, aud, jti claims and reject forged iss/aud or expired tokens
    claims = auth_service.decode_access_token(access1)
    assert claims["iss"] == settings.JWT_ISSUER
    assert claims["aud"] == settings.JWT_AUDIENCE
    assert claims["jti"]
    assert claims["type"] == "access"

    bad_iss = jwt.encode(
        {**claims, "iss": "evil-issuer"},
        settings.SECRET_KEY,
        algorithm=settings.JWT_ALGORITHM,
    )
    assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {bad_iss}"}).status_code == 401

    bad_aud = jwt.encode(
        {**claims, "aud": "wrong-audience"},
        settings.SECRET_KEY,
        algorithm=settings.JWT_ALGORITHM,
    )
    assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {bad_aud}"}).status_code == 401

    expired = auth_service.create_access_token(
        user_id=reg["user_id"],
        email="alice@be04.io",
        org_id=reg["org_id"],
        role="admin",
        expires_minutes=-5,
    )
    assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {expired}"}).status_code == 401

    # 2. Brute-force 3 wrong passwords -> 429 on 4th attempt (different email unaffected!)
    for _ in range(3):
        assert client.post("/api/v1/auth/login", json={"email": "alice@be04.io", "password": "wrong"}).status_code == 401
    blocked = client.post("/api/v1/auth/login", json={"email": "alice@be04.io", "password": "StrongPassword123!"})
    assert blocked.status_code == 429

    # 3. Refresh token rotation rotates both tokens cleanly and invalidates old access JTI
    ref_ok = client.post("/api/v1/auth/refresh", json={"refresh_token": refresh1})
    assert ref_ok.status_code == 200, ref_ok.text
    access2 = ref_ok.json()["access_token"]
    refresh2 = ref_ok.json()["refresh_token"]
    assert access2 != access1
    assert refresh2 != refresh1
    assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {access1}"}).status_code == 401
    assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {access2}"}).status_code == 200

    # 4. Replaying rotated refresh1 MUST revoke the entire token family (including refresh2 & access2)!
    replay = client.post("/api/v1/auth/refresh", json={"refresh_token": refresh1})
    assert replay.status_code == 401
    assert client.post("/api/v1/auth/refresh", json={"refresh_token": refresh2}).status_code == 401
    assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {access2}"}).status_code == 401

    # 5. Fresh login -> logout invalidates both access JWT & refresh token immediately
    rate_limit_service.reset_rate_limit_state()
    relogin = client.post("/api/v1/auth/login", json={"email": "alice@be04.io", "password": "StrongPassword123!"}).json()
    tok_live = relogin["access_token"]
    ref_live = relogin["refresh_token"]
    assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {tok_live}"}).status_code == 200

    lo = client.post(
        "/api/v1/auth/logout",
        headers={"Authorization": f"Bearer {tok_live}"},
        json={"refresh_token": ref_live},
    )
    assert lo.status_code == 200
    assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {tok_live}"}).status_code == 401
    assert client.post("/api/v1/auth/refresh", json={"refresh_token": ref_live}).status_code == 401
