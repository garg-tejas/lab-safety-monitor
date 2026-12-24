"""Links tracks to people by face, across re-entries, videos and restarts.

A track starts with an ID of its own. Once enough good face samples are collected, it
either takes over the ID of the person in the gallery it matches, or is enrolled under
its own ID. The gallery is shared by all sources and reloaded from the database at startup.
"""

import logging
from threading import Lock
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np

from ..core.config import settings
from .association import best_person
from .face_recognition import FaceRecognizer, get_face_recognizer
from .person_gallery import PersonGallery

logger = logging.getLogger(__name__)

FACE_IN_PERSON = 0.6  # share of a face box that must lie on the person


class IdentityResolver:
    def __init__(self):
        self.recognizer = get_face_recognizer()
        self.gallery = PersonGallery(face_threshold=settings.FACE_RECOGNITION_THRESHOLD)
        self._lock = Lock()

    def initialize(self) -> None:
        self.recognizer.initialize()

    def load(self, persons: Iterable[Tuple[str, bytes]]) -> int:
        """Fill the gallery from stored embeddings. Unreadable ones are skipped."""
        with self._lock:
            for person_id, data in persons:
                try:
                    embedding = FaceRecognizer.deserialize_embedding(data)
                except ValueError:
                    logger.warning("Ignoring an unreadable face embedding for %s", person_id)
                    continue
                self.gallery.persons.pop(person_id, None)
                self.gallery.add_person(person_id, embedding)
            return self.gallery.get_person_count()

    def forget(self, person_id: str) -> None:
        with self._lock:
            self.gallery.persons.pop(person_id, None)

    def resolve(self, state, frame: np.ndarray, persons: List[Dict[str, Any]]) -> List[Dict[str, str]]:
        """Set `person_id` on tracked persons. Returns the {"from", "to"} IDs that turned out to be one person.

        Faces are only computed while a confirmed track in view is still unidentified.
        """
        alive = {track.track_id for track in state.tracker.tracks}
        state.identities = {t: pid for t, pid in state.identities.items() if t in alive}
        state.face_samples = {t: samples for t, samples in state.face_samples.items() if t in alive}

        pending = {
            p["track_id"]: p
            for p in persons
            if p["track_state"] == "confirmed" and p["track_id"] not in state.identities
        }
        merged: List[Dict[str, str]] = []
        if pending and state.frame_count % settings.FACE_RECOGNITION_INTERVAL == 0:
            for track_id, embedding in self._faces(frame, persons).items():
                if track_id in pending:
                    state.face_samples.setdefault(track_id, []).append(embedding)
            for track_id, person in pending.items():
                if len(state.face_samples.get(track_id, ())) >= settings.FACE_MIN_SAMPLES:
                    merged += self._identify(state, person)
        for person in persons:
            person["person_id"] = state.identities.get(person["track_id"], person["person_id"])
        return merged

    def _faces(self, frame: np.ndarray, persons: List[Dict[str, Any]]) -> Dict[int, np.ndarray]:
        """The largest usable face per track."""
        found: Dict[int, Tuple[float, np.ndarray]] = {}
        for face in self.recognizer.detect_faces(frame):
            height = face["box"][3] - face["box"][1]
            if face.get("simulated") or face["score"] < settings.FACE_MIN_SCORE or height < settings.FACE_MIN_SIZE:
                continue
            owner = best_person(face, persons, FACE_IN_PERSON)
            if owner is None:
                continue
            track_id = persons[owner]["track_id"]
            if track_id not in found or height > found[track_id][0]:
                embedding = np.asarray(face["embedding"], dtype=np.float32)
                found[track_id] = (height, embedding / max(float(np.linalg.norm(embedding)), 1e-9))
        return {track_id: embedding for track_id, (_, embedding) in found.items()}

    def _identify(self, state, person: Dict[str, Any]) -> List[Dict[str, str]]:
        track_id, own_id = person["track_id"], person["person_id"]
        embedding = np.mean(state.face_samples.pop(track_id), axis=0)
        with self._lock:
            match, _ = self.gallery.find_match(embedding)
            if match in state.identities.values():
                return []  # that person is already in this scene, so the match is wrong: sample again
            person_id = match or own_id
            self.gallery.add_person(person_id, embedding)
            person["face_embedding"] = self.gallery.template(person_id)
        state.identities[track_id] = person_id
        return [{"from": own_id, "to": match}] if match else []
