from typing import Optional

from sqlalchemy import Column, String, DateTime, Integer, LargeBinary
from sqlalchemy.sql import func
from uuid import uuid4
from ..core.database import Base


def generate_uuid():
    return str(uuid4())


class Person(Base):
    """A person. Without face recognition, one track in one run of one source."""

    __tablename__ = "persons"

    id = Column(String, primary_key=True, default=generate_uuid)
    name = Column(String, nullable=True)
    face_embedding = Column(LargeBinary, nullable=True)  # 512 float32 values, see FaceRecognizer
    thumbnail = Column(LargeBinary, nullable=True)
    first_seen = Column(DateTime, server_default=func.now())
    last_seen = Column(DateTime, server_default=func.now())
    violation_count = Column(Integer, default=0)
    frames_seen = Column(Integer, nullable=True)  # processed frames, once the track is confirmed
    frames_compliant = Column(Integer, nullable=True)  # those without a stable violation

    @property
    def compliance_rate(self) -> Optional[float]:
        """Percentage of the processed frames in which the person had no violation. None if not measured."""
        return 100 * self.frames_compliant / self.frames_seen if self.frames_seen else None
