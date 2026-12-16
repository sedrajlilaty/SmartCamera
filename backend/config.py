from functools import lru_cache

from pydantic import Field, SecretStr, field_validator, model_validator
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

    kiosk_key: SecretStr | None = None

    kiosk_rate_limit: int = Field(
        default=60,
        ge=1,
        le=1000,
    )

    kiosk_rate_window_seconds: int = Field(
        default=10,
        ge=1,
        le=3600,
    )

    recognition_session_seconds: int = Field(
        default=10,
        ge=1,
        le=60,
    )

    recognition_frames_per_second: int = Field(
        default=5,
        ge=1,
        le=15,
    )

    recognition_confirmation_seconds: int = Field(
        default=5,
        ge=1,
        le=30,
    )

    recognition_retention_seconds: int = Field(
        default=60,
        ge=10,
        le=3600,
    )

    recognition_max_sessions: int = Field(
        default=128,
        ge=1,
        le=1000,
    )

    match_margin: float = Field(default=0.05, ge=0, le=1)
    vote_window: int = Field(default=10, ge=1, le=100)
    vote_min: int = Field(default=7, ge=1, le=100)
    dedup_seconds: int = Field(default=120, ge=1, le=86400)
    face_quality_enabled: bool = False

    @model_validator(mode="after")
    def validate_voting(self):
        if not self.vote_window / 2 < self.vote_min <= self.vote_window:
            raise ValueError("Vote minimum must be a strict majority within the window")
        if self.vote_window > self.recognition_session_seconds * self.recognition_frames_per_second:
            raise ValueError("Voting window cannot fit in recognition session")
        return self

    @field_validator("kiosk_key")
    @classmethod
    def validate_kiosk_key(
        cls,
        value: SecretStr | None,
    ) -> SecretStr | None:

        if value is None:
            return None

        key = value.get_secret_value()

        if not 32 <= len(key) <= 256:
            raise ValueError(
                "Kiosk key must contain 32 to 256 characters"
            )

        if not key.isascii() or not key.isalnum():
            raise ValueError(
                "Kiosk key must contain ASCII letters and digits"
            )

        return value

    @property
    def session_max_age_seconds(self) -> int:
        return self.session_minutes * 60


@lru_cache
def get_settings() -> Settings:
    return Settings()
