from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Request,
    Response,
    status,
)

from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from backend.attendance.sessions import (
    FrameRateError,
    InvalidSessionStateError,
    SessionBusyError,
    SessionCapacityError,
    SessionError,
    SessionNotFoundError,
    SessionSnapshot,
)

from backend.database import get_db

from backend.dependencies import (
    CurrentRecognitionService,
    CurrentSessionManager,
)

from backend.recognition.service import (
    RecognitionStatus,
)

from backend.schemas import (
    KioskSessionCreate,
    KioskSessionResponse,
)


router = APIRouter(
    prefix="/api/kiosk",
    tags=["kiosk"],
)


Database = Annotated[
    Session,
    Depends(get_db),
]


def session_http_error(
    error: SessionError,
) -> HTTPException:

    if isinstance(error, SessionNotFoundError):
        return HTTPException(
            status_code=404,
            detail="Recognition session not found",
        )

    if isinstance(error, FrameRateError):
        return HTTPException(
            status_code=429,
            detail="Frames are arriving too quickly",
        )

    if isinstance(error, SessionBusyError):
        return HTTPException(
            status_code=409,
            detail="A frame is already being processed",
        )

    if isinstance(error, InvalidSessionStateError):
        return HTTPException(
            status_code=409,
            detail="Invalid recognition session state",
        )

    if isinstance(error, SessionCapacityError):
        return HTTPException(
            status_code=503,
            detail="Recognition session capacity reached",
        )

    return HTTPException(
        status_code=500,
        detail="Recognition session error",
    )


@router.post(
    "/sessions",
    response_model=KioskSessionResponse,
    response_model_exclude_none=True,
    status_code=status.HTTP_201_CREATED,
)
def create_session(
    payload: KioskSessionCreate,
    manager: CurrentSessionManager,
    response: Response,
) -> SessionSnapshot:

    response.headers["Cache-Control"] = "no-store"

    try:
        return manager.create(
            payload.attendance_type,
        )

    except SessionError as error:
        raise session_http_error(error) from error


@router.get(
    "/sessions/{session_id}",
    response_model=KioskSessionResponse,
    response_model_exclude_none=True,
)
def get_session(
    session_id: str,
    manager: CurrentSessionManager,
    response: Response,
) -> SessionSnapshot:

    response.headers["Cache-Control"] = "no-store"

    try:
        return manager.get(session_id)

    except SessionError as error:
        raise session_http_error(error) from error


@router.post(
    "/sessions/{session_id}/cancel",
    response_model=KioskSessionResponse,
    response_model_exclude_none=True,
)
def cancel_session(
    session_id: str,
    manager: CurrentSessionManager,
    response: Response,
) -> SessionSnapshot:

    response.headers["Cache-Control"] = "no-store"

    try:
        return manager.cancel(session_id)

    except SessionError as error:
        raise session_http_error(error) from error


@router.post(
    "/sessions/{session_id}/frames",
    response_model=KioskSessionResponse,
    response_model_exclude_none=True,
)
async def submit_frame(
    session_id: str,
    request: Request,
    response: Response,
    manager: CurrentSessionManager,
    recognition: CurrentRecognitionService,
    db: Database,
) -> SessionSnapshot:

    response.headers["Cache-Control"] = "no-store"

    content_type = (
        request.headers
        .get("content-type", "")
        .split(";", 1)[0]
        .strip()
        .lower()
    )

    if content_type != "image/jpeg":
        raise HTTPException(
            status_code=415,
            detail="Only JPEG images are supported",
        )

    data = await request.body()

    try:
        token = manager.begin_frame(
            session_id,
        )

    except SessionError as error:
        raise session_http_error(error) from error

    processed = False
    result = None

    try:

        result = await run_in_threadpool(
            recognition.process_frame,
            db,
            data,
        )

        if result.status == RecognitionStatus.FRAME_TOO_LARGE:
            raise HTTPException(
                status_code=413,
                detail="Frame is too large",
            )

        if result.status == RecognitionStatus.INVALID_FRAME:
            raise HTTPException(
                status_code=422,
                detail="Invalid JPEG frame",
            )

        if result.status not in (
            RecognitionStatus.MATCHED,
            RecognitionStatus.UNKNOWN,
            RecognitionStatus.NO_FACE,
            RecognitionStatus.MULTIPLE_FACES,
        ):
            raise HTTPException(
                status_code=503,
                detail="Recognition service unavailable",
            )

        processed = True

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=503,
            detail="Recognition service unavailable",
        ) from None

    finally:

        try:
            snapshot = manager.finish_frame(
                session_id,
                token,
                processed=processed,
                result=result if processed else None,
            )

        except SessionError as error:
            raise session_http_error(error) from error

    return snapshot


@router.post("/sessions/{session_id}/finalize", response_model=KioskSessionResponse, response_model_exclude_none=True)
def finalize_session(session_id: str, request: Request, response: Response, manager: CurrentSessionManager, db: Database) -> SessionSnapshot:
    response.headers["Cache-Control"] = "no-store"
    service = getattr(request.app.state, "attendance_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Attendance service unavailable")
    try:
        return manager.finalize(session_id, lambda sid, kind, decision: service.record(db, sid, kind, decision))
    except SessionError as error:
        raise session_http_error(error) from error
    except Exception:
        raise HTTPException(status_code=503, detail="Attendance service unavailable") from None
