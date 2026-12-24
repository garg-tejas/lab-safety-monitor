"""
Face Recognition using InsightFace

Provides face detection and embedding extraction for person re-identification.
"""

import logging
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from ..core.config import settings
from ..core.model_status import ModelUnavailableError

logger = logging.getLogger(__name__)

EMBEDDING_SIZE = 512


class FaceRecognizer:
    """
    Face detection and recognition using InsightFace.

    Uses RetinaFace for detection and ArcFace for embeddings.
    """

    def __init__(self, threshold: float = 0.6, mock_mode: bool = False):
        self.mock_mode = mock_mode
        self.last_error = None
        self.app = None
        self.threshold = threshold
        self._initialized = False

    def initialize(self):
        """Lazy initialization of InsightFace."""
        if self.mock_mode:
            self._initialized = True
            return
        if self._initialized:
            return

        try:
            from insightface.app import FaceAnalysis

            self.app = FaceAnalysis(
                name="buffalo_l",
                allowed_modules=["detection", "recognition"],
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            )
            self.app.prepare(ctx_id=0, det_size=(640, 640))
            self._initialized = True
            logger.info("InsightFace loaded")
            self.last_error = None
        except Exception as e:
            self.app = None
            self._initialized = False
            self.last_error = "Face recognition unavailable. Check InsightFace dependencies and weights. No identities were inferred."
            raise ModelUnavailableError(self.last_error) from e

    def detect_faces(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detect faces in frame and extract embeddings.

        Args:
            frame: BGR numpy array from OpenCV

        Returns:
            List of face detections with boxes and embeddings
        """
        if self.mock_mode:
            return self._mock_detect(frame)
        if not self._initialized:
            self.initialize()

        if self.app is None:
            raise ModelUnavailableError(self.last_error or "Face recognition model is unavailable; no identities were inferred.")

        try:
            faces = self.app.get(frame)

            results = []
            for face in faces:
                results.append(
                    {
                        "box": face.bbox.tolist(),
                        "embedding": face.embedding,
                        "score": float(face.det_score),
                        "landmarks": face.landmark_2d_106.tolist()
                        if face.landmark_2d_106 is not None
                        else None,
                    }
                )

            return results
        except Exception as e:
            self.last_error = "Face recognition inference failed. No identities were inferred."
            raise ModelUnavailableError(self.last_error) from e

    def _mock_detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """Mock face detection for development."""
        return [
            {
                "simulated": True,
                "inference_mode": "mock",
                "box": [150, 80, 250, 200],
                "embedding": np.random.randn(512).astype(np.float32),
                "score": 0.98,
                "landmarks": None,
            }
        ]

    def compare_embeddings(
        self, embedding1: np.ndarray, embedding2: np.ndarray
    ) -> float:
        """
        Compare two face embeddings using cosine similarity.

        Returns:
            Similarity score between 0 and 1
        """
        if embedding1 is None or embedding2 is None:
            return 0.0

        # Normalize embeddings
        e1 = embedding1 / np.linalg.norm(embedding1)
        e2 = embedding2 / np.linalg.norm(embedding2)

        # Cosine similarity
        similarity = np.dot(e1, e2)

        return float(similarity)

    def find_matching_person(
        self, embedding: np.ndarray, known_embeddings: List[Tuple[str, np.ndarray]]
    ) -> Optional[Tuple[str, float]]:
        """
        Find the best matching person from known embeddings.

        Args:
            embedding: Face embedding to match
            known_embeddings: List of (person_id, embedding) tuples

        Returns:
            Tuple of (person_id, similarity) if match found, else None
        """
        if embedding is None or not known_embeddings:
            return None

        best_match = None
        best_score = 0.0

        for person_id, known_embedding in known_embeddings:
            similarity = self.compare_embeddings(embedding, known_embedding)

            if similarity > best_score and similarity >= self.threshold:
                best_score = similarity
                best_match = person_id

        if best_match:
            return (best_match, best_score)

        return None

    @staticmethod
    def serialize_embedding(embedding: np.ndarray) -> bytes:
        """Raw little-endian float32, so that reading it back cannot run code (pickle can)."""
        return np.asarray(embedding, dtype="<f4").tobytes()

    @staticmethod
    def deserialize_embedding(data: bytes) -> np.ndarray:
        """Deserialize embedding from database."""
        embedding = np.frombuffer(data, dtype="<f4")
        if embedding.size != EMBEDDING_SIZE or not np.isfinite(embedding).all():
            raise ValueError("Not a stored face embedding")
        return embedding


# Singleton instance
_recognizer = None


def get_face_recognizer() -> FaceRecognizer:
    global _recognizer
    if _recognizer is None:
        _recognizer = FaceRecognizer(settings.FACE_RECOGNITION_THRESHOLD, settings.USE_MOCK_FACE)
    return _recognizer
