import os
import pathlib
import sqlite3
import subprocess
import duckdb
import pytest

from config import settings
from helpers import isolated_app_client
from services import connector_service, federation_service


@pytest.fixture()
def isolated_env(monkeypatch):
    with isolated_app_client(monkeypatch, prefix="autosage_sec08_") as env:
        yield env


def test_sqlite_connector_blocks_production_arbitrary_paths_uri_bypasses_and_symlinks(isolated_env, monkeypatch, tmp_path):
    """SEC-08: Restrict SQLite connectors in production, sandbox in dev, reject URI tricks/symlinks, allow :memory:."""
    client, _, _, _ = isolated_env

    # Set explicit sandbox directory inside tmp_path
    sandbox = tmp_path / "sqlite_sandbox"
    sandbox.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside_dir"
    outside.mkdir(parents=True, exist_ok=True)

    sandbox_db = sandbox / "allowed.db"
    c = sqlite3.connect(str(sandbox_db))
    c.execute("CREATE TABLE items (id INT, name TEXT)")
    c.execute("INSERT INTO items VALUES (1, 'alpha')")
    c.commit()
    c.close()

    outside_db = outside / "host_secret.db"
    c2 = sqlite3.connect(str(outside_db))
    c2.execute("CREATE TABLE secrets (token TEXT)")
    c2.execute("INSERT INTO secrets VALUES ('top-secret')")
    c2.commit()
    c2.close()

    monkeypatch.setattr(settings, "SQLITE_CONNECTOR_ALLOWED_DIR", str(sandbox))

    reg = client.post(
        "/api/v1/auth/register",
        json={"email": "sec08@example.com", "password": "Password123!", "org_name": "Sec08 Org"},
    ).json()
    hdr = {"Authorization": f"Bearer {reg['access_token']}"}
    pid = client.post("/api/v1/projects", headers=hdr, json={"name": "Sec08 Proj"}).json()["id"]

    # 1. Legitimate sandbox file allowed in development
    ok_res = client.post(
        f"/api/v1/projects/{pid}/connectors",
        headers=hdr,
        json={"name": "SandboxDB", "connector_type": "sqlite", "config": {"path": str(sandbox_db)}},
    )
    assert ok_res.status_code == 200, ok_res.text
    prev = client.post(
        f"/api/v1/connectors/{ok_res.json()['connection']['id']}/preview",
        headers=hdr,
        json={"sql_or_table": "items", "limit": 5},
    )
    assert prev.status_code == 200
    assert prev.json()["rows"][0]["name"] == "alpha"

    # 2. Arbitrary filesystem path outside sandbox rejected (connector + federation)
    for bad_path in (str(outside_db), str(sandbox / ".." / "outside_dir" / "host_secret.db"), "/etc/passwd"):
        r = client.post(
            f"/api/v1/projects/{pid}/connectors",
            headers=hdr,
            json={"name": "Escape", "connector_type": "sqlite", "config": {"path": bad_path}, "test_before_save": False},
        )
        assert r.status_code == 400
        with duckdb.connect() as con:
            with pytest.raises(ValueError):
                federation_service._bind_connection_node(
                    con, 0, {"connector_type": "sqlite", "table_name": "secrets", "config": {"path": bad_path}}, 10
                )

    # 3. Internal platform DB rejected
    internal_db = connector_service._active_sqlite_db_path()
    assert internal_db is not None
    assert (
        client.post(
            f"/api/v1/projects/{pid}/connectors",
            headers=hdr,
            json={"name": "Internal", "connector_type": "sqlite", "config": {"path": str(internal_db)}, "test_before_save": False},
        ).status_code
        == 400
    )

    # 4. URI query parameter / file: / percent-encoding bypasses rejected
    for bad_uri in (
        f"file:{outside_db.as_posix()}?mode=ro",
        f"file:///{sandbox_db.as_posix()}",
        f"sqlite:///{sandbox_db.as_posix()}?mode=ro",
        f"sqlite:///{sandbox_db.as_posix()}#frag",
        f"sqlite://{outside_db.as_posix()}",
        f"{sandbox.as_posix()}/%2e%2e/outside_dir/host_secret.db",
        "\\\\evil-server\\share\\db.sqlite",
    ):
        r = client.post(
            f"/api/v1/projects/{pid}/connectors",
            headers=hdr,
            json={"name": "BadURI", "connector_type": "sqlite", "config": {"uri": bad_uri}, "test_before_save": False},
        )
        assert r.status_code == 400, f"URI '{bad_uri}' should be rejected"

    # 5. Symlink / NTFS junction escape inside sandbox rejected
    link_dir = sandbox / "escape_dir"
    try:
        os.symlink(str(outside), str(link_dir), target_is_directory=True)
    except (OSError, NotImplementedError):
        res = subprocess.run(["cmd", "/c", "mklink", "/J", str(link_dir), str(outside)], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr

    r_sym = client.post(
        f"/api/v1/projects/{pid}/connectors",
        headers=hdr,
        json={"name": "SymlinkEscape", "connector_type": "sqlite", "config": {"path": str(link_dir / "host_secret.db")}},
    )
    assert r_sym.status_code == 400

    # 6. Production mode disables ALL local filesystem SQLite connectors (including sandbox & internal DB)
    monkeypatch.setattr(settings, "ENV", "production")
    r_prod = client.post(
        f"/api/v1/projects/{pid}/connectors",
        headers=hdr,
        json={"name": "ProdSQLite", "connector_type": "sqlite", "config": {"path": str(sandbox_db)}, "test_before_save": False},
    )
    assert r_prod.status_code == 400
    assert "production" in r_prod.text.lower()

    # 7. In-memory SQLite (:memory:) continues working
    conn_mem = connector_service._connect_sql("sqlite", {"path": ":memory:"})
    try:
        cur = conn_mem.cursor()
        cur.execute("SELECT 42")
        assert cur.fetchone()[0] == 42
    finally:
        conn_mem.close()
