from backend.main import create_app
from backend.config import Settings


def test_application_wiring_is_lazy():
    def factory():
        raise AssertionError("Engine must not load during app creation")
    settings = Settings(_env_file=None, secret_key="x"*64)
    first = create_app(settings, engine_factory=factory)
    second = create_app(settings, engine_factory=factory)
    assert first.state.recognition_sessions is not second.state.recognition_sessions
    assert first.state.embedding_cache is not second.state.embedding_cache
    assert "/api/kiosk/sessions/{session_id}/finalize" in first.openapi()["paths"]
