"""Admin sign-in: hashed password, signed expiring token, limit on wrong attempts."""
import time

import pytest
from fastapi.testclient import TestClient

from app import admin as admin_module
from app.admin import AdminAuth, TooManyAttempts, hash_password, verify_password
from app.config import Settings

KEY = {"X-API-Key": "test-secret"}
FAST = hash_password("s3cret", iterations=1000)


def test_password_hash():
    assert FAST.startswith("pbkdf2_sha256$1000$") and "s3cret" not in FAST
    assert hash_password("s3cret", 1000) != FAST                      # a new salt every time
    assert verify_password("s3cret", FAST) and not verify_password("S3cret", FAST)
    for broken in ("", "s3cret", "md5$1$a$b", "pbkdf2_sha256$x$a$b", "pbkdf2_sha256$1000$!!$??"):
        assert not verify_password("s3cret", broken)
    assert verify_password("admin1806", Settings().admin_password_hash)
    assert "admin1806" not in repr(Settings()) and "pbkdf2" not in repr(Settings())


def test_token():
    auth = AdminAuth("admin", FAST, "secret", session_seconds=60)
    assert auth.login("admin", "wrong") is None and auth.login("root", "s3cret") is None
    session = auth.login("admin", "s3cret")
    assert session["username"] == "admin" and auth.check(session["token"])
    body, signature = session["token"].rsplit(".", 1)
    late = str(int(body.split(".")[0]) + 999) + "." + body.split(".")[1]
    for bad in (None, "", "a.b.c", body + ".x", late + "." + signature, session["token"] + "x"):
        assert not auth.check(bad)
    assert not AdminAuth("admin", FAST, "other secret").check(session["token"])
    assert AdminAuth("admin", FAST, "secret").check(session["token"])       # same secret: survives a restart
    expired = AdminAuth("admin", FAST, "secret", session_seconds=-1)
    assert not expired.check(expired.login("admin", "s3cret")["token"])
    assert not AdminAuth("admin", "", "secret").check(session["token"])     # no hash configured: no admin


def test_wrong_attempts_are_limited(monkeypatch):
    auth = AdminAuth("admin", FAST)
    for _ in range(admin_module.MAX_FAILURES):
        assert auth.login("admin", "no", "1.2.3.4") is None
    with pytest.raises(TooManyAttempts):
        auth.login("admin", "s3cret", "1.2.3.4")
    assert auth.login("admin", "s3cret", "5.6.7.8")                      # another address is not blocked
    now = time.time()
    monkeypatch.setattr(admin_module.time, "time", lambda: now + admin_module.FAILURE_WINDOW + 1)
    assert auth.login("admin", "s3cret", "1.2.3.4")


def test_api(tmp_path):
    from app.main import create_app
    app = create_app(Settings(models_dir=tmp_path / "missing", api_key="test-secret", enable_browser=False,
                              enable_requests=False, admin_password_hash=FAST))
    with TestClient(app) as client:
        login = {"username": "admin", "password": "s3cret"}
        assert client.post("/api/v1/admin/login", json=login).status_code == 401          # no API key
        wrong = client.post("/api/v1/admin/login", headers=KEY, json={"username": "admin", "password": "x"})
        assert wrong.status_code == 401 and wrong.json()["detail"] == "Wrong user name or password"
        assert client.post("/api/v1/admin/login", headers=KEY, json={"username": "admin"}).status_code == 422
        token = client.post("/api/v1/admin/login", headers=KEY, json=login).json()["token"]
        assert client.get("/api/v1/admin/me", headers=KEY).status_code == 401
        assert client.get("/api/v1/admin/me", headers={**KEY, "X-Admin-Token": token}).json() == {"username": "admin"}
        for _ in range(admin_module.MAX_FAILURES):
            client.post("/api/v1/admin/login", headers=KEY, json={"username": "admin", "password": "x"})
        assert client.post("/api/v1/admin/login", headers=KEY, json=login).status_code == 429
