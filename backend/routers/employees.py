
from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Request,
    Response,
    status,
)
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.dependencies import CurrentAdmin
from backend.models import (
    AttendanceEvent,
    Embedding,
    Employee,
    utc_now,
)
from backend.recognition.cache import EmbeddingCache
from backend.schemas import (
    EmployeeCreate,
    EmployeeResponse,
    EmployeeUpdate,
)


router = APIRouter(
    prefix="/api/employees",
    tags=["employees"],
)

Database = Annotated[Session, Depends(get_db)]

EMPLOYEE_HAS_ATTENDANCE_MESSAGE = (
    "This employee has attendance records "
    "and should be deactivated instead of deleted."
)


def get_embedding_cache(
    request: Request,
) -> EmbeddingCache:
    return request.app.state.embedding_cache


Cache = Annotated[
    EmbeddingCache,
    Depends(get_embedding_cache),
]


def _get_employee(
    employee_id: int,
    db: Session,
) -> Employee:
    employee = db.get(Employee, employee_id)

    if employee is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Employee not found",
        )

    return employee


@router.get("", response_model=list[EmployeeResponse])
def list_employees(
    _: CurrentAdmin,
    db: Database,
) -> list[Employee]:
    return list(
        db.scalars(
            select(Employee).order_by(Employee.id)
        )
    )


@router.post(
    "",
    response_model=EmployeeResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_employee(
    data: EmployeeCreate,
    _: CurrentAdmin,
    db: Database,
    cache: Cache,
) -> Employee:
    employee = Employee(**data.model_dump())

    with cache.mutation(db):
        db.add(employee)

    db.refresh(employee)

    return employee


@router.get(
    "/{employee_id}",
    response_model=EmployeeResponse,
)
def get_employee(
    employee_id: int,
    _: CurrentAdmin,
    db: Database,
) -> Employee:
    return _get_employee(employee_id, db)


@router.patch(
    "/{employee_id}",
    response_model=EmployeeResponse,
)
def update_employee(
    employee_id: int,
    data: EmployeeUpdate,
    _: CurrentAdmin,
    db: Database,
    cache: Cache,
) -> Employee:

    with cache.mutation(db):
        employee = _get_employee(employee_id, db)

        for field, value in data.model_dump(
            exclude_unset=True
        ).items():
            setattr(employee, field, value)

    db.refresh(employee)

    return employee


@router.post(
    "/{employee_id}/withdraw-consent",
    response_model=EmployeeResponse,
)
def withdraw_consent(
    employee_id: int,
    _: CurrentAdmin,
    db: Database,
    cache: Cache,
) -> Employee:

    with cache.mutation(db):
        employee = _get_employee(employee_id, db)

        db.execute(
            delete(Embedding).where(
                Embedding.employee_id == employee_id
            )
        )

        employee.active = False

        if employee.consent_withdrawn_at is None:
            employee.consent_withdrawn_at = utc_now()

    db.refresh(employee)

    return employee


@router.delete(
    "/{employee_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_employee(
    employee_id: int,
    _: CurrentAdmin,
    db: Database,
    cache: Cache,
) -> Response:

    with cache.mutation(db):
        employee = _get_employee(employee_id, db)

        event_count = db.scalar(
            select(func.count())
            .select_from(AttendanceEvent)
            .where(
                AttendanceEvent.employee_id == employee_id
            )
        )

        if event_count:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=EMPLOYEE_HAS_ATTENDANCE_MESSAGE,
            )

        db.delete(employee)

    return Response(
        status_code=status.HTTP_204_NO_CONTENT
    )
