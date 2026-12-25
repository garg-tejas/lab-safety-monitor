"""Identity through the real pipeline, gallery and database, with scripted faces."""

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings, settings
from app.main import app
from app.ml import identity as identity_module
from app.ml import pipeline as pipeline_module
from app.ml.face_recognition import FaceRecognizer
from app.ml.pipeline import DetectionPipeline

LEFT, RIGHT = [100, 50, 300, 400], [400, 50, 600, 400]
MASK = "face mask"


def vector(seed):
    v = np.random.default_rng(seed).normal(size=512).astype(np.float32)
    return v / np.linalg.norm(v)


ANA, BEN = vector(1), vector(2)


def noisy(embedding, seed):
    """Another photo of the same person: cosine similarity of about 0.8."""
    v = embedding + 0.75 * vector(seed)
    return 12.0 * v / np.linalg.norm(v)


class Scene:
    """Detector and face recognizer in one. `people` maps a body box to that person's face."""

    segmenter_name = "none"
    simulated = False

    def __init__(self):
        self.people, self.face_calls, self.seed, self.face_size = [], 0, 100, 60

    def initialize(self):
        pass

    def detect(self, frame):
        return {
            "simulated": self.simulated,
            "persons": [{"box": list(body), "score": 0.9} for body, _ in self.people],
            "violation_detections": {MASK: [{"box": [b[0] + 50, 60, b[0] + 100, 110], "score": 0.8} for b, _ in self.people]},
        }

    def detect_faces(self, frame):
        self.face_calls += 1
        faces = []
        for body, face in self.people:
            if face is not None:
                self.seed += 1
                box = [body[0] + 50, 60, body[0] + 100, 60 + self.face_size]
                faces.append({"box": box, "score": 0.9, "embedding": noisy(face, self.seed)})
        return faces


@pytest.fixture
def scene(app_db, monkeypatch):
    scene = Scene()
    monkeypatch.setattr(settings, "ENABLE_FACE_RECOGNITION", True)
    monkeypatch.setattr(settings, "FACE_RECOGNITION_INTERVAL", 1)
    monkeypatch.setattr(pipeline_module, "get_detector", lambda: scene)
    monkeypatch.setattr(identity_module, "get_face_recognizer", lambda: scene)
    return scene


def play(pipeline, scene, people, frames=8, source="a"):
    scene.people = people
    for _ in range(frames):
        result = pipeline.process_frame(np.zeros((480, 640, 3), np.uint8), source)
    return [p["person_id"] for p in result["persons"]]


def test_person_keeps_the_id_after_leaving_and_in_another_video(scene):
    pipeline = DetectionPipeline()
    [ana] = play(pipeline, scene, [(LEFT, ANA)])
    play(pipeline, scene, [], frames=settings.TRACK_IDLE_FRAMES + 2)
    assert play(pipeline, scene, [(RIGHT, ANA)]) == [ana]
    assert play(pipeline, scene, [(LEFT, ANA)], source="b") == [ana]


def test_different_people_get_different_ids(scene):
    pipeline = DetectionPipeline()
    ana, ben = play(pipeline, scene, [(LEFT, ANA), (RIGHT, BEN)])
    assert ana != ben
    assert play(pipeline, scene, [(LEFT, BEN), (RIGHT, ANA)], source="b") == [ben, ana]


def test_two_people_in_one_scene_never_share_an_id(scene):
    ids = play(DetectionPipeline(), scene, [(LEFT, ANA), (RIGHT, ANA)], frames=20)
    assert len(set(ids)) == 2


@pytest.mark.parametrize("face,size", [(None, 60), (ANA, 20)])
def test_without_a_usable_face_a_track_keeps_its_own_id(scene, face, size):
    scene.face_size = size
    pipeline = DetectionPipeline()
    first = play(pipeline, scene, [(LEFT, face)])
    second = play(pipeline, scene, [(LEFT, face)], source="b")
    assert first != second
    assert pipeline.identity.gallery.get_person_count() == 0


def test_faces_are_not_computed_once_everyone_is_known(scene):
    pipeline = DetectionPipeline()
    play(pipeline, scene, [(LEFT, ANA)], frames=50)
    assert scene.face_calls == settings.FACE_MIN_SAMPLES


def test_simulated_people_never_reach_the_gallery(scene):
    scene.simulated = True
    pipeline = DetectionPipeline()
    play(pipeline, scene, [(LEFT, ANA)])
    assert scene.face_calls == 0


def test_mock_detector_does_not_need_the_face_model(scene, monkeypatch):
    scene.mock_mode = True
    assert DetectionPipeline().status()["identity"] == "off"


def test_switched_off_by_default():
    assert Settings(_env_file=None).ENABLE_FACE_RECOGNITION is False


def test_mock_faces_are_not_reported_as_insightface(scene, monkeypatch):
    monkeypatch.setattr(settings, "USE_MOCK_FACE", True)
    assert DetectionPipeline().status()["identity"] == "mock"


def test_stored_embedding_is_plain_data():
    data = FaceRecognizer.serialize_embedding(ANA)
    assert np.array_equal(FaceRecognizer.deserialize_embedding(data), ANA)
    import pickle

    with pytest.raises(ValueError):
        FaceRecognizer.deserialize_embedding(pickle.dumps(ANA))


def upload_and_run(client, path):
    import time

    with open(path, "rb") as f:
        name = client.post("/api/stream/upload", files={"file": (path.name, f, "video/mp4")}).json()["filename"]
    job_id = client.post("/api/stream/process", json={"video_path": name}).json()["job_id"]
    for _ in range(1000):
        job = client.get(f"/api/stream/jobs/{job_id}").json()
        if job["status"] in ("completed", "failed"):
            assert job["status"] == "completed", job
            return job
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def start_app(monkeypatch):
    """A fresh process: nothing is remembered except what is in the database."""
    monkeypatch.setattr(pipeline_module, "_pipeline", None)
    return TestClient(app, client=("127.0.0.1", 5000))


def test_identity_survives_a_restart_and_events_follow_the_person(scene, tmp_path, monkeypatch):
    path = tmp_path / "lab.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 480))
    [writer.write(np.zeros((480, 640, 3), np.uint8)) for _ in range(20)]
    writer.release()
    scene.people = [(LEFT, ANA)]

    with start_app(monkeypatch) as client:
        assert client.get("/health").json()["inference"]["identity"] == "insightface"
        assert upload_and_run(client, path)["persons_count"] == 1
        [ana] = client.get("/api/persons").json()["persons"]
        assert client.patch(f"/api/persons/{ana['id']}", json={"name": "Ana"}).json()["name"] == "Ana"
        assert client.get("/api/persons").json()["persons"][0]["last_seen"] == ana["last_seen"]

    with start_app(monkeypatch) as client:
        # The second event opens under the new track's own ID, before the face is recognised.
        assert upload_and_run(client, path)["persons_count"] == 1
        listing = client.get("/api/persons").json()
        assert listing["total"] == 1
        [person] = listing["persons"]
        assert (person["id"], person["name"], person["violation_count"]) == (ana["id"], "Ana", 2)
        found = client.get("/api/events").json()["events"]
        assert [e["person_id"] for e in found] == [ana["id"]] * 2
        assert not any(e["is_ongoing"] for e in found)

        assert client.patch(f"/api/persons/{ana['id']}", json={"name": None}).json()["name"] is None
        assert client.delete(f"/api/persons/{ana['id']}/face").status_code == 204

    with start_app(monkeypatch) as client:
        upload_and_run(client, path)
        assert client.get("/api/persons").json()["total"] == 2  # forgotten, so enrolled as someone new
