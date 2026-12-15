
from collections import deque
from collections.abc import Callable
from hashlib import sha256
from hmac import compare_digest
from threading import Lock
from time import monotonic

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from backend.config import Settings


class KioskAuthenticator:
    """Authenticate requests using a configured kiosk key."""

    def __init__(self, key: str | None) -> None:
        self._digest = (
            sha256(key.encode("utf-8")).digest()
            if key is not None
            else None
        )

    @property
    def is_configured(self) -> bool:
        return self._digest is not None

    def verify(self, provided_key: bytes | None) -> bool:
        if self._digest is None:
            return False

        if provided_key is None:
            return False

        if not 32 <= len(provided_key) <= 256:
            return False

        provided_digest = sha256(
            provided_key
        ).digest()

        return compare_digest(
            self._digest,
            provided_digest,
        )


class KioskRateLimiter:
    """Bounded, thread-safe sliding-window rate limiter."""

    def __init__(
        self,
        limit: int,
        window_seconds: int,
        max_clients: int = 1024,
        clock: Callable[[], float] = monotonic,
    ) -> None:

        if min(limit, window_seconds, max_clients) <= 0:
            raise ValueError(
                "Rate limiter settings must be positive"
            )

        self._limit = limit
        self._window_seconds = window_seconds
        self._max_clients = max_clients
        self._clock = clock

        self._entries: dict[str, deque[float]] = {}
        self._lock = Lock()

    def _discard_expired(self, now: float) -> None:
        empty_keys = []

        for key, entries in self._entries.items():

            while (
                entries
                and now - entries[0] >= self._window_seconds
            ):
                entries.popleft()

            if not entries:
                empty_keys.append(key)

        for key in empty_keys:
            del self._entries[key]

    def allow(self, key: str) -> bool:

        with self._lock:
            now = self._clock()

            self._discard_expired(now)

            if key not in self._entries:

                if len(self._entries) >= self._max_clients:
                    return False

                self._entries[key] = deque()

            entries = self._entries[key]

            if len(entries) >= self._limit:
                return False

            entries.append(now)

            return True


class KioskSecurityMiddleware:
    """Protect all kiosk endpoints before request processing."""

    def __init__(
        self,
        app: ASGIApp,
        settings: Settings,
    ) -> None:

        self._app = app

        key = (
            settings.kiosk_key.get_secret_value()
            if settings.kiosk_key is not None
            else None
        )

        self._authenticator = KioskAuthenticator(key)

        self._limiter = KioskRateLimiter(
            limit=settings.kiosk_rate_limit,
            window_seconds=settings.kiosk_rate_window_seconds,
        )

        self._max_body_bytes = settings.max_frame_bytes

    @staticmethod
    def _is_kiosk_path(path: str) -> bool:
        return (
            path == "/api/kiosk"
            or path.startswith("/api/kiosk/")
        )

    @staticmethod
    async def _reject(
        scope: Scope,
        receive: Receive,
        send: Send,
        status_code: int,
        detail: str,
    ) -> None:

        response = JSONResponse(
            status_code=status_code,
            content={"detail": detail},
        )

        await response(scope, receive, send)

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:

        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        if not self._is_kiosk_path(scope["path"]):
            await self._app(scope, receive, send)
            return

        if not self._authenticator.is_configured:
            await self._reject(
                scope, receive, send,
                503,
                "Kiosk is not configured",
            )
            return

        client = scope.get("client")

        client_key = (
            client[0]
            if client is not None
            else "unknown-client"
        )

        if not self._limiter.allow(client_key):
            await self._reject(
                scope, receive, send,
                429,
                "Too many kiosk requests",
            )
            return

        keys = [
            value
            for name, value in scope.get("headers", [])
            if name.lower() == b"x-kiosk-key"
        ]

        if (
            len(keys) != 1
            or not self._authenticator.verify(keys[0])
        ):
            await self._reject(
                scope, receive, send,
                401,
                "Invalid kiosk credentials",
            )
            return

        content_lengths = [
            value
            for name, value in scope.get("headers", [])
            if name.lower() == b"content-length"
        ]

        declared_length: int | None = None

        if content_lengths:

            if (
                len(content_lengths) != 1
                or not content_lengths[0].isdigit()
                or len(content_lengths[0]) > 20
            ):
                await self._reject(
                    scope, receive, send,
                    400,
                    "Invalid content length",
                )
                return

            declared_length = int(content_lengths[0])

            if declared_length > self._max_body_bytes:
                await self._reject(
                    scope, receive, send,
                    413,
                    "Request body is too large",
                )
                return

        body = bytearray()

        while True:
            message = await receive()

            if message["type"] == "http.disconnect":
                return

            if message["type"] != "http.request":
                await self._reject(
                    scope, receive, send,
                    400,
                    "Invalid request",
                )
                return

            chunk = message.get("body", b"")

            if (
                len(body) + len(chunk)
                > self._max_body_bytes
            ):
                await self._reject(
                    scope, receive, send,
                    413,
                    "Request body is too large",
                )
                return

            body.extend(chunk)

            if not message.get("more_body", False):
                break

        if (
            declared_length is not None
            and declared_length != len(body)
        ):
            await self._reject(
                scope, receive, send,
                400,
                "Content length mismatch",
            )
            return

        payload = bytes(body)
        body.clear()

        delivered = False

        async def replay_body():
            nonlocal delivered

            if not delivered:
                delivered = True

                return {
                    "type": "http.request",
                    "body": payload,
                    "more_body": False,
                }

            return await receive()

        await self._app(
            scope,
            replay_body,
            send,
        )
