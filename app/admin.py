"""Admin sign-in for the review pages of the web app.

The password is never stored: the configuration holds a salted PBKDF2-SHA256 hash
(``pbkdf2_sha256$<iterations>$<salt b64>$<hash b64>``). A correct sign-in returns a signed token that
expires; admin routes take it in the ``X-Admin-Token`` header.

Make a hash for another password:  python -m app.admin
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import threading
import time
from collections import defaultdict, deque

ITERATIONS = 600_000
MAX_FAILURES = 5            # wrong sign-ins from one address ...
FAILURE_WINDOW = 300        # ... in this many seconds, then 429 until the window passes


def hash_password(password: str, iterations: int = ITERATIONS) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations)
    return f"pbkdf2_sha256${iterations}${base64.b64encode(salt).decode()}${base64.b64encode(digest).decode()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, iterations, salt, digest = stored.split("$")
        if scheme != "pbkdf2_sha256" or not 1 <= int(iterations) <= 10_000_000:
            return False
        expected = base64.b64decode(digest, validate=True)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode(), base64.b64decode(salt, validate=True), int(iterations))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(actual, expected)


class TooManyAttempts(Exception):
    pass


class AdminAuth:
    def __init__(self, username: str, password_hash: str, secret: str = "", session_seconds: int = 8 * 3600):
        self.username = username
        self.password_hash = password_hash
        # Without a configured secret, tokens last until this process restarts.
        self._secret = (secret or secrets.token_urlsafe(32)).encode()
        self.session_seconds = session_seconds
        self._failures: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return bool(self.username and self.password_hash)

    def _sign(self, body: str) -> str:
        return base64.urlsafe_b64encode(hmac.new(self._secret, body.encode(), hashlib.sha256).digest()).decode().rstrip("=")

    def login(self, username: str, password: str, client: str = "") -> dict | None:
        """The token for a correct user name and password, else None. TooManyAttempts after repeated failures."""
        now = time.time()
        with self._lock:
            recent = self._failures[client]
            while recent and now - recent[0] > FAILURE_WINDOW:
                recent.popleft()
            if len(recent) >= MAX_FAILURES:
                raise TooManyAttempts
            if len(self._failures) > 10_000:                      # forget addresses with nothing recent
                for key in [k for k, v in self._failures.items() if not v]:
                    del self._failures[key]
        name_ok = hmac.compare_digest(username.encode(), self.username.encode())
        password_ok = verify_password(password, self.password_hash)     # always run: same time for any user name
        if not (self.enabled and name_ok and password_ok):
            with self._lock:
                self._failures[client].append(now)
            return None
        with self._lock:
            self._failures.pop(client, None)
        expires = int(now) + self.session_seconds
        body = f"{expires}.{secrets.token_urlsafe(8)}"
        return {"token": f"{body}.{self._sign(body)}", "expires_at": expires, "username": self.username}

    def check(self, token: str | None) -> bool:
        if not self.enabled or not token or token.count(".") != 2:
            return False
        body, _, signature = token.rpartition(".")
        if not hmac.compare_digest(signature.encode(), self._sign(body).encode()):
            return False
        expires = body.split(".")[0]
        return expires.isdigit() and int(expires) > time.time()


if __name__ == "__main__":
    import getpass
    print("ADMIN_PASSWORD_HASH=" + hash_password(getpass.getpass("New admin password: ")))
