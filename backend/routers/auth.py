from typing import Annotated

from fastapi import APIRouter, Cookie, Depends, HTTPException, Request, Response, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.dependencies import CurrentAdmin
from backend.models import Admin
from backend.schemas import AdminResponse, LoginRequest
from backend.security import verify_password


router = APIRouter(prefix="/api/auth", tags=["authentication"])


def _client_key(request: Request, username: str) -> str:
    host = request.client.host if request.client else "unknown"
    return f"{host}:{username.casefold()}"


@router.post("/login", response_model=AdminResponse)
def login(
    credentials: LoginRequest,
    request: Request,
    response: Response,
    db: Annotated[Session, Depends(get_db)],
) -> Admin:
    key = _client_key(request, credentials.username)
    if not request.app.state.login_limiter.allow(key):
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail="Too many login attempts")
    admin = db.scalar(select(Admin).where(Admin.username == credentials.username))
    if admin is None or not verify_password(credentials.password, admin.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials")
    request.app.state.login_limiter.reset(key)
    settings = request.app.state.settings
    response.set_cookie(
        key="attendance_session",
        value=request.app.state.session_signer.create(admin.id),
        max_age=settings.session_max_age_seconds,
        httponly=True,
        secure=settings.cookie_secure,
        samesite="lax",
        path="/",
    )
    return admin


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(
    _: CurrentAdmin,
    request: Request,
    response: Response,
    attendance_session: Annotated[str, Cookie()],
) -> None:
    request.app.state.session_signer.revoke(attendance_session)
    response.delete_cookie("attendance_session", path="/", httponly=True, samesite="lax")


@router.get("/me", response_model=AdminResponse)
def current_admin(admin: CurrentAdmin) -> Admin:
    return admin
