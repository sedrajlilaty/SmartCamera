from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="ATTENDANCE_", extra="ignore")

    secret_key: str = Field(min_length=32)
    database_url: str = "sqlite:///./attendance.db"
    frontend_origin: str = "http://localhost:5173"
    session_max_age_seconds: int = Field(default=1800, ge=60, le=86400)
    login_rate_limit: int = Field(default=5, ge=1, le=100)
    login_rate_window_seconds: int = Field(default=60, ge=1, le=3600)
    cookie_secure: bool = False


@lru_cache
def get_settings() -> Settings:
    return Settings()
