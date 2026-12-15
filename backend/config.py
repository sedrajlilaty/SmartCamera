
from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from config import MATCH_THRESHOLD


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="ATTENDANCE_",
        extra="ignore",
    )

    secret_key: str = Field(min_length=32)

    database_url: str = "sqlite:///./attendance.db"

    frontend_origin: str = "http://localhost:5173"

    session_minutes: int = Field(
        default=30,
        ge=5,
        le=480,
    )

    login_rate_limit: int = Field(
        default=5,
        ge=1,
        le=100,
    )

    login_rate_window_seconds: int = Field(
        default=60,
        ge=1,
        le=3600,
    )

    cookie_secure: bool = False

    match_threshold: float = Field(
        default=MATCH_THRESHOLD,
        ge=0.0,
        le=1.0,
    )
    max_frame_bytes: int = Field(
        default=2 * 1024 * 1024,
        ge=1024,
        le=10 * 1024 * 1024,
    )

    max_frame_pixels: int = Field(
        default=1920 * 1080,
        ge=1,
        le=4096 * 4096,
    )
    @property
    def session_max_age_seconds(self) -> int:
        return self.session_minutes * 60


@lru_cache
def get_settings() -> Settings:
    return Settings()
