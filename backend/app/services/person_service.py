from typing import List, Optional, Tuple
from datetime import datetime

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from ..ml.face_recognition import FaceRecognizer
from ..models.event import ComplianceEvent
from ..models.person import Person


class PersonService:
    """Service for creating and updating person records."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_all_embeddings(self) -> List[Tuple[str, bytes]]:
        """Fetch all stored person embeddings."""
        result = await self.session.execute(
            select(Person.id, Person.face_embedding).where(Person.face_embedding.isnot(None))
        )
        return result.all()

    async def merge(self, old_id: str, known_id: str) -> None:
        """Move everything recorded under a track's temporary ID to the person it turned out to be."""
        known = await self.get_or_create_person(known_id)
        old = await self.get_person(old_id)
        if old is None:
            return
        await self.session.flush()
        await self.session.execute(
            update(ComplianceEvent).where(ComplianceEvent.person_id == old_id).values(person_id=known_id)
        )
        known.total_events = (known.total_events or 0) + (old.total_events or 0)
        known.violation_count = (known.violation_count or 0) + (old.violation_count or 0)
        known.first_seen = min(known.first_seen, old.first_seen)
        await self.session.delete(old)
        await self.session.flush()

    async def get_person(self, person_id: str) -> Optional[Person]:
        """Get a person by ID."""
        return await self.session.get(Person, person_id)

    async def get_or_create_person(self, person_id: str, embedding: Optional[object] = None) -> Person:
        """Get or create a person record, refresh its last-seen time and store a new embedding if given."""
        person = await self.get_person(person_id)
        now = datetime.now()
        if person is None:
            person = Person(id=person_id, first_seen=now, last_seen=now, total_events=0, violation_count=0)
            self.session.add(person)
        else:
            person.last_seen = now
        if embedding is not None:
            person.face_embedding = FaceRecognizer.serialize_embedding(embedding)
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
