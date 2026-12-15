
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.config import Settings, get_settings
from backend.kiosk_security import KioskSecurityMiddleware
from backend.recognition.cache import EmbeddingCache
from backend.routers import auth, employees
from backend.security import LoginRateLimiter, SessionSigner


def create_app(settings: Settings | None = None) -> FastAPI:
    app_settings = settings or get_settings()

    app = FastAPI(
        title="Face Attendance API",
        version="1.0.0",
    )

    app.state.settings = app_settings

    app.state.session_signer = SessionSigner(
        app_settings.secret_key,
        app_settings.session_max_age_seconds,
    )

    app.state.login_limiter = LoginRateLimiter(
        app_settings.login_rate_limit,
        app_settings.login_rate_window_seconds,
    )

    app.state.embedding_cache = EmbeddingCache(
        threshold=app_settings.match_threshold,
    )

    app.add_middleware(
        KioskSecurityMiddleware,
        settings=app_settings,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[app_settings.frontend_origin],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(auth.router)
    app.include_router(employees.router)

    return app


app = create_app()
