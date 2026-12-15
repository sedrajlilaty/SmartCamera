
import asyncio

import pytest
from fastapi import Request
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.config import Settings
from backend.kiosk_security import (
    KioskAuthenticator,
    KioskRateLimiter,
    KioskSecurityMiddleware,
)
from backend.main import create_app


TEST_KEY = "a" * 64
WRONG_KEY = "b" * 64

AUTH_HEADERS = {
    "X-Kiosk-Key": TEST_KEY,
}


def make_settings(**overrides):
    values = {
        "_env_file": None,
        "secret_key": "synthetic-test-secret-with-32-characters",
        "kiosk_key": TEST_KEY,
        "kiosk_rate_limit": 60,
        "kiosk_rate_window_seconds": 10,
        "max_frame_bytes": 1024,
    }

    values.update(overrides)

    return Settings(**values)


def make_app(**overrides):
    app = create_app(
        make_settings(**overrides)
    )

    @app.get("/api/kiosk/test")
    async def kiosk_test():
        return {"authorized": True}

    @app.post("/api/kiosk/test")
    async def kiosk_body(request: Request):
        data = await request.body()

        return {"size": len(data)}

    @app.get("/api/public/test")
    async def public_test():
        return {"public": True}

    @app.get("/api/kiosk-other")
    async def similar_path():
        return {"public": True}

    return app


@pytest.fixture
def kiosk_client():
    with TestClient(make_app()) as client:
        yield client


def test_authenticator_valid_key():
    auth = KioskAuthenticator(TEST_KEY)

    assert auth.verify(
        TEST_KEY.encode()
    ) is True


def test_authenticator_wrong_key():
    auth = KioskAuthenticator(TEST_KEY)

    assert auth.verify(
        WRONG_KEY.encode()
    ) is False


def test_authenticator_missing_key():
    auth = KioskAuthenticator(TEST_KEY)

    assert auth.verify(None) is False


def test_authenticator_unconfigured():
    auth = KioskAuthenticator(None)

    assert auth.is_configured is False
    assert auth.verify(TEST_KEY.encode()) is False


@pytest.mark.parametrize(
    "key",
    ["", "short", "a" * 257, "é" * 64, " " * 64],
)
def test_invalid_configured_key(key):
    with pytest.raises(ValidationError):
        make_settings(kiosk_key=key)


def test_secret_key_is_masked():
    settings = make_settings()

    assert TEST_KEY not in repr(settings)


def test_valid_kiosk_request(kiosk_client):
    response = kiosk_client.get(
        "/api/kiosk/test",
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 200
    assert response.json() == {
        "authorized": True
    }


def test_missing_kiosk_key(kiosk_client):
    response = kiosk_client.get(
        "/api/kiosk/test"
    )

    assert response.status_code == 401


def test_wrong_kiosk_key(kiosk_client):
    response = kiosk_client.get(
        "/api/kiosk/test",
        headers={"X-Kiosk-Key": WRONG_KEY},
    )

    assert response.status_code == 401


def test_duplicate_kiosk_keys(kiosk_client):
    response = kiosk_client.get(
        "/api/kiosk/test",
        headers=[
            ("X-Kiosk-Key", TEST_KEY),
            ("X-Kiosk-Key", TEST_KEY),
        ],
    )

    assert response.status_code == 401


def test_unconfigured_kiosk():
    with TestClient(
        make_app(kiosk_key=None)
    ) as client:

        response = client.get(
            "/api/kiosk/test",
            headers=AUTH_HEADERS,
        )

    assert response.status_code == 503


def test_public_endpoint_unaffected(kiosk_client):
    response = kiosk_client.get(
        "/api/public/test"
    )

    assert response.status_code == 200


def test_similar_path_is_not_protected(kiosk_client):
    response = kiosk_client.get(
        "/api/kiosk-other"
    )

    assert response.status_code == 200


def test_kiosk_root_is_protected(kiosk_client):
    response = kiosk_client.get(
        "/api/kiosk"
    )

    assert response.status_code == 401


def test_unknown_kiosk_endpoint_is_protected(
    kiosk_client,
):
    response = kiosk_client.get(
        "/api/kiosk/nonexistent"
    )

    assert response.status_code == 401


def test_kiosk_key_does_not_grant_admin_access(
    kiosk_client,
):
    response = kiosk_client.get(
        "/api/employees",
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 401


def test_valid_request_body(kiosk_client):
    response = kiosk_client.post(
        "/api/kiosk/test",
        headers=AUTH_HEADERS,
        content=b"synthetic-data",
    )

    assert response.status_code == 200
    assert response.json()["size"] == 14


def test_empty_request_body(kiosk_client):
    response = kiosk_client.post(
        "/api/kiosk/test",
        headers=AUTH_HEADERS,
        content=b"",
    )

    assert response.status_code == 200
    assert response.json()["size"] == 0


def test_body_size_boundary(kiosk_client):
    response = kiosk_client.post(
        "/api/kiosk/test",
        headers=AUTH_HEADERS,
        content=b"x" * 1024,
    )

    assert response.status_code == 200
    assert response.json()["size"] == 1024


def test_oversized_body(kiosk_client):
    response = kiosk_client.post(
        "/api/kiosk/test",
        headers=AUTH_HEADERS,
        content=b"x" * 1025,
    )

    assert response.status_code == 413


def test_authentication_before_body_validation(
    kiosk_client,
):
    response = kiosk_client.post(
        "/api/kiosk/test",
        content=b"x" * 2048,
    )

    assert response.status_code == 401


def test_rate_limiter_boundary():
    limiter = KioskRateLimiter(
        limit=3,
        window_seconds=10,
        clock=lambda: 0.0,
    )

    assert limiter.allow("client") is True
    assert limiter.allow("client") is True
    assert limiter.allow("client") is True
    assert limiter.allow("client") is False


def test_rate_limiter_window_expiration():
    now = 0.0

    limiter = KioskRateLimiter(
        limit=1,
        window_seconds=10,
        clock=lambda: now,
    )

    assert limiter.allow("client") is True

    now = 9.9

    assert limiter.allow("client") is False

    now = 10.0

    assert limiter.allow("client") is True


def test_rate_limiter_client_isolation():
    limiter = KioskRateLimiter(
        limit=1,
        window_seconds=10,
    )

    assert limiter.allow("client-a") is True
    assert limiter.allow("client-a") is False
    assert limiter.allow("client-b") is True


def test_rate_limiter_client_capacity():
    now = 0.0

    limiter = KioskRateLimiter(
        limit=1,
        window_seconds=10,
        max_clients=2,
        clock=lambda: now,
    )

    assert limiter.allow("a") is True
    assert limiter.allow("b") is True
    assert limiter.allow("c") is False

    now = 10.0

    assert limiter.allow("c") is True


def test_api_rate_limiting():
    with TestClient(
        make_app(kiosk_rate_limit=2)
    ) as client:

        for _ in range(2):
            response = client.get(
                "/api/kiosk/test",
                headers=AUTH_HEADERS,
            )

            assert response.status_code == 200

        response = client.get(
            "/api/kiosk/test",
            headers=AUTH_HEADERS,
        )

        assert response.status_code == 429


def test_failed_authentication_is_rate_limited():
    with TestClient(
        make_app(kiosk_rate_limit=2)
    ) as client:

        for _ in range(2):
            response = client.get(
                "/api/kiosk/test"
            )

            assert response.status_code == 401

        response = client.get(
            "/api/kiosk/test"
        )

        assert response.status_code == 429


def test_public_requests_do_not_consume_kiosk_limit():
    with TestClient(
        make_app(kiosk_rate_limit=1)
    ) as client:

        for _ in range(5):
            assert client.get(
                "/api/public/test"
            ).status_code == 200

        response = client.get(
            "/api/kiosk/test",
            headers=AUTH_HEADERS,
        )

        assert response.status_code == 200


def test_cors_preflight(kiosk_client):
    origin = (
        kiosk_client.app.state.settings.frontend_origin
    )

    response = kiosk_client.options(
        "/api/kiosk/test",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "X-Kiosk-Key",
        },
    )

    assert response.status_code == 200

    assert response.headers[
        "access-control-allow-origin"
    ] == origin


def test_cors_headers_on_rejected_request(
    kiosk_client,
):
    origin = (
        kiosk_client.app.state.settings.frontend_origin
    )

    response = kiosk_client.get(
        "/api/kiosk/test",
        headers={"Origin": origin},
    )

    assert response.status_code == 401

    assert response.headers[
        "access-control-allow-origin"
    ] == origin


def run_asgi_request(chunks, extra_headers=None):
    """Test raw ASGI messages without HTTP client normalization."""

    messages = []
    received_body = []
    app_calls = 0

    async def downstream(scope, receive, send):
        nonlocal app_calls

        app_calls += 1

        message = await receive()

        received_body.append(
            message.get("body", b"")
        )

        await send({
            "type": "http.response.start",
            "status": 200,
            "headers": [],
        })

        await send({
            "type": "http.response.body",
            "body": b"OK",
        })

    middleware = KioskSecurityMiddleware(
        downstream,
        make_settings(),
    )

    headers = [
        (b"x-kiosk-key", TEST_KEY.encode())
    ]

    headers.extend(extra_headers or [])

    scope = {
        "type": "http",
        "path": "/api/kiosk/test",
        "method": "POST",
        "headers": headers,
        "client": ("127.0.0.1", 12345),
    }

    pending = iter([
        {
            "type": "http.request",
            "body": chunk,
            "more_body": index < len(chunks) - 1,
        }
        for index, chunk in enumerate(chunks)
    ])

    async def receive():
        return next(
            pending,
            {"type": "http.disconnect"},
        )

    async def send(message):
        messages.append(message)

    asyncio.run(
        middleware(scope, receive, send)
    )

    status = next(
        message["status"]
        for message in messages
        if message["type"] == "http.response.start"
    )

    return status, received_body, app_calls


def test_chunked_body_without_content_length():
    status, bodies, calls = run_asgi_request(
        [b"a" * 500, b"b" * 500]
    )

    assert status == 200
    assert calls == 1

    assert bodies == [
        b"a" * 500 + b"b" * 500
    ]


def test_oversized_chunked_body():
    status, bodies, calls = run_asgi_request(
        [b"a" * 600, b"b" * 600]
    )

    assert status == 413
    assert calls == 0
    assert bodies == []


def test_false_content_length():
    status, _, calls = run_asgi_request(
        [b"abc"],
        [(b"content-length", b"2")],
    )

    assert status == 400
    assert calls == 0


def test_invalid_content_length():
    status, _, calls = run_asgi_request(
        [b"abc"],
        [(b"content-length", b"invalid")],
    )

    assert status == 400
    assert calls == 0


def test_duplicate_content_length():
    status, _, calls = run_asgi_request(
        [b"abc"],
        [
            (b"content-length", b"3"),
            (b"content-length", b"3"),
        ],
    )

    assert status == 400
    assert calls == 0


def test_declared_oversized_content_length():
    status, _, calls = run_asgi_request(
        [b"abc"],
        [(b"content-length", b"2048")],
    )

    assert status == 413
    assert calls == 0
