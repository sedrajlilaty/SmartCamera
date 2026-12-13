from typing import Annotated

from fastapi import Cookie, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models import Admin


def require_admin(
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    attendance_session: Annotated[str | None, Cookie()] = None,
) -> Admin:
    if attendance_session is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required")
    admin_id = request.app.state.session_signer.read(attendance_session)
    admin = db.get(Admin, admin_id) if admin_id is not None else None
    if admin is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired session")
    return admin


CurrentAdmin = Annotated[Admin, Depends(require_admin)]
