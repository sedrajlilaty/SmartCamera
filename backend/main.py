from fastapi import FastAPI
from contextlib import asynccontextmanager
import asyncio
from backend.database import build_engine
from sqlalchemy.orm import sessionmaker
from backend.attendance.worker import finalize_ready
from fastapi.middleware.cors import CORSMiddleware

from backend.config import Settings, get_settings
from backend.kiosk_security import KioskSecurityMiddleware
from backend.recognition.cache import EmbeddingCache
from backend.routers import auth, employees, kiosk
from backend.attendance.sessions import SessionManager
from backend.attendance.voting import VotingConfig
from backend.attendance.service import AttendanceService
from backend.recognition.lazy_engine import LazyFaceEngine, create_face_engine
from backend.recognition.service import RecognitionService
from backend.recognition.quality import assess_face
from backend.security import LoginRateLimiter, SessionSigner


def create_app(settings: Settings | None = None, *, engine_factory=create_face_engine) -> FastAPI:
    app_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = build_engine(app_settings.database_url)
        sessions = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
        stop = asyncio.Event()

        async def run():
            while not stop.is_set():
                await asyncio.to_thread(finalize_ready, app.state.recognition_sessions, app.state.attendance_service, sessions)
                try:
                    await asyncio.wait_for(stop.wait(), timeout=0.25)
                except TimeoutError:
                    pass

        task = asyncio.create_task(run())
        try:
            yield
        finally:
            stop.set()
            try:
                await task
            finally:
                engine.dispose()

    app = FastAPI(
        lifespan=lifespan,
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
        margin=app_settings.match_margin,
    )

    app.state.recognition_sessions = SessionManager(
        session_seconds=app_settings.recognition_session_seconds,
        frames_per_second=app_settings.recognition_frames_per_second,
        confirmation_seconds=app_settings.recognition_confirmation_seconds,
        retention_seconds=app_settings.recognition_retention_seconds,
        max_sessions=app_settings.recognition_max_sessions,
        voting_config=VotingConfig(app_settings.vote_window, app_settings.vote_min, app_settings.match_threshold),
    )
    app.state.recognition_service = RecognitionService(
        LazyFaceEngine(engine_factory), app.state.embedding_cache,
        app_settings.max_frame_bytes, app_settings.max_frame_pixels,
        quality_check=assess_face if app_settings.face_quality_enabled else None,
    )
    app.state.attendance_service = AttendanceService(app.state.embedding_cache, app_settings.dedup_seconds)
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
    app.include_router(kiosk.router)

    return app


app = create_app()
