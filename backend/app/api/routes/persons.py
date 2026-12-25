from fastapi import APIRouter, Depends, Query, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, desc
from typing import List, Optional
from datetime import datetime
from pydantic import BaseModel, ConfigDict

from ...core.database import get_db
from ...ml.pipeline import get_pipeline
from ...models.person import Person


class PersonResponse(BaseModel):
    id: str
    name: Optional[str]
    first_seen: datetime
    last_seen: datetime
    violation_count: float
    compliance_rate: Optional[float]

    model_config = ConfigDict(from_attributes=True)


class PersonUpdate(BaseModel):
    """Request model for updating person details."""

    name: Optional[str] = None


class PersonListResponse(BaseModel):
    persons: List[PersonResponse]
    total: int


router = APIRouter(prefix="/persons", tags=["persons"])


@router.get("", response_model=PersonListResponse)
async def get_persons(
    page: int = Query(1, ge=1, le=1_000_000),
    page_size: int = Query(20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
):
    """Get paginated list of tracked persons."""
    count_query = select(func.count(Person.id))
    total = await db.scalar(count_query) or 0

    query = (
        select(Person)
        .order_by(desc(Person.last_seen))
        .offset((page - 1) * page_size)
        .limit(page_size)
    )

    result = await db.execute(query)
    persons = result.scalars().all()

    return PersonListResponse(persons=[PersonResponse.model_validate(p) for p in persons], total=total)


@router.get("/{person_id}", response_model=PersonResponse)
async def get_person(person_id: str, db: AsyncSession = Depends(get_db)):
    """Get a single person by ID."""
    person = await db.get(Person, person_id)

    if not person:
        raise HTTPException(status_code=404, detail="Person not found")

    return PersonResponse.model_validate(person)


@router.delete("/{person_id}/face", status_code=204)
async def delete_face(person_id: str, db: AsyncSession = Depends(get_db)):
    """Erase a person's stored face embedding. Their events stay."""
    person = await db.get(Person, person_id)
    if not person:
        raise HTTPException(status_code=404, detail="Person not found")
    person.face_embedding = None
    await db.commit()
    get_pipeline().forget_face(person_id)


@router.patch("/{person_id}", response_model=PersonResponse)
async def update_person(
    person_id: str,
    update: PersonUpdate,
    db: AsyncSession = Depends(get_db),
):
    """
    Update person details (e.g., assign a name to an identified person).

    This is useful for admins to label automatically detected persons
    with their actual names.
    """
    person = await db.get(Person, person_id)

    if not person:
        raise HTTPException(status_code=404, detail="Person not found")

    if "name" in update.model_fields_set:  # null clears the name
        person.name = update.name

    await db.commit()
    await db.refresh(person)

    return PersonResponse.model_validate(person)
