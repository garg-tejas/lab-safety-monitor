import io

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routes import stream
from app.core.config import settings


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "VIDEOS_DIR", tmp_path / "videos")
    monkeypatch.setattr(settings, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(settings, "MAX_UPLOAD_MB", 1)
    stream.processing_manager.jobs.clear()
    app = FastAPI()
    app.include_router(stream.router, prefix="/api")
    return TestClient(app)


def upload(client, name, data=b"x" * 10):
    return client.post("/api/stream/upload", files={"file": (name, io.BytesIO(data), "video/mp4")})


def test_upload_strips_directory_components(client, tmp_path):
    res = upload(client, "../../evil.mp4")
    assert res.status_code == 200 and res.json()["filename"] == "evil.mp4"
    assert (tmp_path / "videos" / "evil.mp4").exists()
    assert not (tmp_path.parent / "evil.mp4").exists()


def test_upload_never_replaces_an_existing_video(client, tmp_path):
    first = upload(client, "a.mp4", b"first").json()["filename"]
    second = upload(client, "a.mp4", b"second").json()["filename"]
    assert first != second
    assert (tmp_path / "videos" / first).read_bytes() == b"first"


def test_upload_rejects_non_video(client):
    assert upload(client, "notes.txt").status_code == 400


def test_upload_enforces_size_limit_and_removes_partial_file(client, tmp_path):
    res = upload(client, "big.mp4", b"x" * (2 * 1024 * 1024))
    assert res.status_code == 413
    assert not (tmp_path / "videos" / "big.mp4").exists()


def test_process_unknown_and_outside_paths_are_rejected(client, tmp_path):
    secret = tmp_path / "secret.mp4"
    secret.write_bytes(b"x")
    assert client.post("/api/stream/process", json={"video_path": str(secret)}).status_code == 404
    assert client.post("/api/stream/process", json={"video_path": "nope.mp4"}).status_code == 404
    assert client.post("/api/stream/process", json={"video_path": "x.txt"}).status_code == 400


def test_delete_cannot_escape_videos_dir(client, tmp_path):
    (tmp_path / "videos").mkdir()
    victim = tmp_path / "victim.mp4"
    victim.write_bytes(b"x")
    assert client.delete("/api/stream/videos/..%5Cvictim.mp4").status_code in (400, 404)
    assert victim.exists()


def test_uppercase_extensions_are_listed(client):
    upload(client, "IMG_1.MOV")
    assert [v["filename"] for v in client.get("/api/stream/videos").json()["videos"]] == ["IMG_1.MOV"]


def test_deleting_a_video_forgets_its_finished_jobs_and_is_refused_while_one_is_open(client):
    upload(client, "a.mp4")
    job_id = stream.processing_manager.create_job("a.mp4")
    assert client.delete("/api/stream/videos/a.mp4").status_code == 409
    stream.processing_manager.update_job(job_id, status="completed")
    assert client.delete("/api/stream/videos/a.mp4").status_code == 200
    assert client.get("/api/stream/jobs").json() == {"jobs": []}


def test_processed_list_is_not_shadowed_by_job_route(client):
    res = client.get("/api/stream/processed/list")
    assert res.status_code == 200 and res.json() == {"videos": []}


def test_job_registry_evicts_oldest_finished_jobs(client, monkeypatch):
    monkeypatch.setattr(settings, "MAX_RETAINED_JOBS", 3)
    ids = []
    for i in range(5):
        job_id = stream.processing_manager.create_job(f"v{i}.mp4")
        stream.processing_manager.update_job(job_id, status="completed")
        ids.append(job_id)
    assert len(stream.processing_manager.jobs) <= 3
    assert ids[0] not in stream.processing_manager.jobs and ids[-1] in stream.processing_manager.jobs
