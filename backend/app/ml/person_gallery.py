"""
Person Re-Identification Gallery

Stores person feature galleries (face embeddings + appearance features) for
re-identifying individuals across track deletions and re-entries.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np


@dataclass
class PersonRecord:
    """Stores features for a single person across multiple detections."""

    person_id: str
    face_embeddings: List[np.ndarray] = field(default_factory=list)


class PersonGallery:
    """Known persons, matched by face."""

    def __init__(
        self,
        face_threshold: float = 0.6,
        max_features_per_person: int = 50,
    ):
        self.face_threshold = face_threshold
        self.max_features_per_person = max_features_per_person

        self.persons: Dict[str, PersonRecord] = {}

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))

    def _mean_embedding(self, embeddings: List[np.ndarray]) -> np.ndarray:
        """Compute mean of embedding list."""
        return np.mean(embeddings, axis=0)

    def template(self, person_id: str) -> np.ndarray:
        """Mean face embedding of a person, scaled to unit length. This is what is stored."""
        mean = self._mean_embedding(self.persons[person_id].face_embeddings)
        return mean / max(float(np.linalg.norm(mean)), 1e-9)

    def add_person(self, person_id: str, face_embedding: np.ndarray) -> None:
        """Add a face to a new or known person."""
        record = self.persons.setdefault(person_id, PersonRecord(person_id))
        if len(record.face_embeddings) < self.max_features_per_person:
            record.face_embeddings.append(face_embedding)

    def find_match(self, face_embedding: np.ndarray) -> Optional[str]:
        """Best matching person, or None."""
        best_match_id: Optional[str] = None
        best_score = 0.0
        for person_id, record in self.persons.items():
            score = self._cosine_similarity(face_embedding, self._mean_embedding(record.face_embeddings))
            if score > best_score and score >= self.face_threshold:
                best_match_id, best_score = person_id, score
        return best_match_id

    def get_person_count(self) -> int:
        """Get total number of unique persons in gallery."""
        return len(self.persons)
