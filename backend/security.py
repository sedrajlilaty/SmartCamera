from collections import defaultdict, deque
from datetime import datetime, timezone
from threading import Lock
from time import monotonic

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer


password_hasher = PasswordHasher()


def hash_password(password: str) -> str:
    return password_hasher.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return password_hasher.verify(password_hash, password)
    except (VerificationError, InvalidHashError):
        return False


class SessionSigner:
    def __init__(self, secret_key: str, max_age_seconds: int) -> None:
        self._serializer = URLSafeTimedSerializer(secret_key, salt="admin-session")
        self._max_age_seconds = max_age_seconds
        self._revoked: dict[str, float] = {}
        self._lock = Lock()

    def create(self, admin_id: int) -> str:
        issued_at = datetime.now(timezone.utc).isoformat()
        return self._serializer.dumps({"admin_id": admin_id, "issued_at": issued_at})

    def read(self, token: str) -> int | None:
        now = monotonic()
        with self._lock:
            self._discard_expired_revocations(now)
            if token in self._revoked:
                return None
        try:
            payload = self._serializer.loads(token, max_age=self._max_age_seconds)
            return int(payload["admin_id"])
        except (BadSignature, SignatureExpired, KeyError, TypeError, ValueError):
            return None

    def revoke(self, token: str) -> None:
        now = monotonic()
        with self._lock:
            self._discard_expired_revocations(now)
            self._revoked[token] = now + self._max_age_seconds

    def _discard_expired_revocations(self, now: float) -> None:
        expired = [token for token, expires_at in self._revoked.items() if expires_at <= now]
        for token in expired:
            del self._revoked[token]


class LoginRateLimiter:
    def __init__(self, attempts: int, window_seconds: int) -> None:
        self._attempts = attempts
        self._window_seconds = window_seconds
        self._entries: dict[str, deque[float]] = defaultdict(deque)
        self._lock = Lock()

    def allow(self, key: str) -> bool:
        now = monotonic()
        with self._lock:
            entries = self._entries[key]
            while entries and now - entries[0] >= self._window_seconds:
                entries.popleft()
            if len(entries) >= self._attempts:
                return False
            entries.append(now)
            return True

    def reset(self, key: str) -> None:
        with self._lock:
            self._entries.pop(key, None)
