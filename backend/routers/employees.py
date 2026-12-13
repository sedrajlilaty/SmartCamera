from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.dependencies import CurrentAdmin
from backend.models import Employee
from backend.schemas import EmployeeCreate, EmployeeResponse, EmployeeUpdate


router = APIRouter(prefix="/api/employees", tags=["employees"])
Database = Annotated[Session, Depends(get_db)]


def _get_employee(employee_id: int, db: Session) -> Employee:
    employee = db.get(Employee, employee_id)
    if employee is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Employee not found")
    return employee


@router.get("", response_model=list[EmployeeResponse])
def list_employees(_: CurrentAdmin, db: Database) -> list[Employee]:
    return list(db.scalars(select(Employee).order_by(Employee.id)))


@router.post("", response_model=EmployeeResponse, status_code=status.HTTP_201_CREATED)
def create_employee(data: EmployeeCreate, _: CurrentAdmin, db: Database) -> Employee:
    employee = Employee(**data.model_dump())
    db.add(employee)
    db.commit()
    db.refresh(employee)
    return employee


@router.get("/{employee_id}", response_model=EmployeeResponse)
def get_employee(employee_id: int, _: CurrentAdmin, db: Database) -> Employee:
    return _get_employee(employee_id, db)


@router.patch("/{employee_id}", response_model=EmployeeResponse)
def update_employee(employee_id: int, data: EmployeeUpdate, _: CurrentAdmin, db: Database) -> Employee:
    employee = _get_employee(employee_id, db)
    for field, value in data.model_dump(exclude_unset=True).items():
        setattr(employee, field, value)
    db.commit()
    db.refresh(employee)
    return employee


@router.delete("/{employee_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_employee(employee_id: int, _: CurrentAdmin, db: Database) -> Response:
    employee = _get_employee(employee_id, db)
    db.delete(employee)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
