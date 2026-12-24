from typing import Optional
from datetime import datetime

from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from ..models.person import Person


class PersonService:
    """Service for creating and updating person records."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_person(self, person_id: str) -> Optional[Person]:
        """Get a person by ID."""
        return await self.session.get(Person, person_id)

    async def get_or_create_person(self, person_id: str) -> Person:
        """Get or create a person record and refresh its last-seen time."""
        person = await self.get_person(person_id)
        now = datetime.now()
        if person is None:
            person = Person(id=person_id, first_seen=now, last_seen=now, total_events=0, violation_count=0)
            self.session.add(person)
        else:
            person.last_seen = now
        return person

    async def increment_event_counts(self, person_id: str, is_violation: bool):
        """Increment total events and violations for a person."""
        person = await self.get_person(person_id)
        if person is None:
            return

        total_events = (person.total_events or 0) + 1
        violation_count = (person.violation_count or 0) + (1 if is_violation else 0)

        await self.session.execute(
            update(Person)
            .where(Person.id == person_id)
            .values(
                total_events=total_events,
                violation_count=violation_count,
                last_seen=datetime.now(),
            )
        )
