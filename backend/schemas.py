from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator
from backend.attendance.sessions import SessionState
from backend.models import AttendanceType

class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=1, max_length=1024)


class AdminResponse(BaseModel):
    id: int
    username: str

    model_config = ConfigDict(from_attributes=True)


class EmployeeCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    active: bool = True
    consent_at: datetime

    @field_validator("name")
    @classmethod
    def clean_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("name cannot be blank")
        return value

    @field_validator("consent_at")
    @classmethod
    def require_consent_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("consent_at must include a timezone")
        return value


class EmployeeUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    active: bool | None = None
    consent_at: datetime | None = None

    @field_validator("name")
    @classmethod
    def clean_optional_name(cls, value: str | None) -> str | None:
        if value is None:
            raise ValueError("name cannot be null")
        value = value.strip()
        if not value:
            raise ValueError("name cannot be blank")
        return value

    @field_validator("active")
    @classmethod
    def reject_null_active(cls, value: bool | None) -> bool:
        if value is None:
            raise ValueError("active cannot be null")
        return value

    @field_validator("consent_at")
    @classmethod
    def validate_optional_consent(cls, value: datetime | None) -> datetime:
        if value is None:
            raise ValueError("consent_at cannot be null")
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("consent_at must include a timezone")
        return value


class EmployeeResponse(BaseModel):
    id: int
    name: str
    active: bool
    consent_at: datetime
    consent_withdrawn_at: datetime | None = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)

class KioskSessionCreate(BaseModel):
    attendance_type: AttendanceType

    model_config = ConfigDict(
        extra="forbid",
    )


class KioskSessionResponse(BaseModel):
    session_id: str

    attendance_type: AttendanceType

    state: SessionState

    created_at: datetime

    expires_at: datetime

    frames_processed: int
    employee_name: str | None = None
    attendance_timestamp: datetime | None = None
    deduplicated: bool | None = None

    model_config = ConfigDict(
        from_attributes=True,
    )