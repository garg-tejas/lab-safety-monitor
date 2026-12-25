"""The real app, pipeline, tracker, filter and database, with scripted model output."""

import asyncio
import contextlib
import threading
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.api.routes import stream
from app.core import database
from app.main import app
from app.ml import pipeline as pipeline_module
from app.ml.pipeline import DetectionPipeline, is_sampled
from app.ml.stream_processor import LiveFeedResponse, LiveSession, generate_live_stream
from app.models.event import ComplianceEvent

FRAME = np.zeros((480, 640, 3), np.uint8)
GOGGLES = "safety goggles"


class ScriptedDetector:
    """`script(n)` gives the item missing in the nth call: a name, None for clean, or "empty"."""

    segmenter_name = "none"

    def __init__(self, script=lambda n: GOGGLES):
        self.script, self.calls = script, 0
        self.lock = threading.Lock()

    def initialize(self):
        pass

    def detect(self, frame):
        assert self.lock.acquire(blocking=False), "models were called concurrently"
        try:
            time.sleep(0.001)
            missing = self.script(self.calls)
            self.calls += 1
        finally:
            self.lock.release()
        violations = {missing: [{"box": [150, 60, 250, 110], "score": 0.8}]} if missing else {}
        return {"persons": [{"box": [100, 50, 300, 400], "score": 0.9}], "violation_detections": violations}


def install(monkeypatch, script=lambda n: GOGGLES):
    monkeypatch.setattr(pipeline_module, "get_detector", lambda: ScriptedDetector(script))
    pipeline = DetectionPipeline()
    monkeypatch.setattr(pipeline_module, "_pipeline", pipeline)
    return pipeline


@pytest.fixture
def client(app_db):
    with TestClient(app, client=("127.0.0.1", 5000)) as client:
        yield client


def video(path, frames, fps):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 480))
    for _ in range(frames):
        writer.write(FRAME)
    writer.release()
    return path


def process(client, tmp_path, frames=60, fps=30.0, name="lab.mp4"):
    source = video(tmp_path / name, frames, fps)
    with open(source, "rb") as f:
        name = client.post("/api/stream/upload", files={"file": (name, f, "video/mp4")}).json()["filename"]
    return run(client, name)


def run(client, name):
    job_id = client.post("/api/stream/process", json={"video_path": name}).json()["job_id"]
    deadline = time.time() + 30
    while time.time() < deadline:
        job = client.get(f"/api/stream/jobs/{job_id}").json()
        if job["status"] in ("completed", "failed"):
            return job
        time.sleep(0.02)
    raise AssertionError("job did not finish")


@pytest.fixture(autouse=True)
def scripted(monkeypatch, app_db):
    install(monkeypatch)


def test_video_that_ends_during_a_violation(client, tmp_path):
    job = process(client, tmp_path)
    assert (job["status"], job["unique_events"], job["persons_count"]) == ("completed", 1, 1)

    listing = client.get("/api/events")
    assert listing.status_code == 200
    [event] = listing.json()["events"]
    assert event["missing_ppe"] == [GOGGLES]
    assert event["is_ongoing"] is False
    assert event["video_source"] == "lab.mp4"
    # 60 frames at 30 fps sampled at 10 fps; the track is confirmed on its 3rd frame.
    assert (event["start_frame"], event["end_frame"]) == (3, 20)
    assert event["end_seconds"] - event["start_seconds"] == pytest.approx(1.7, abs=0.05)

    assert client.get("/api/stats/by-ppe").json() == [{"ppe_type": GOGGLES, "count": 1}]
    assert client.get("/api/events/recent/violations").json()[0]["id"] == event["id"]
    replay = client.get(f"/api/stream/processed/{job['id']}/stream").content
    assert replay.count(b"--frame") == job["processed_frames"] == 20
    snapshot = client.get(f"/api/events/{event['id']}/snapshot")
    assert snapshot.headers["content-type"] == "image/jpeg" and snapshot.content[:2] == b"\xff\xd8"
    assert client.get(f"/api/stream/processed/{job['id']}").status_code == 200


@pytest.mark.parametrize("query", ["stats/timeline?days=9999999", "events?page=999999999999999999", "persons?page=999999999999999999"])
def test_out_of_range_numbers_are_rejected(client, query):
    assert client.get(f"/api/{query}").status_code == 422


def test_responses_do_not_reveal_server_paths(client, tmp_path):
    process(client, tmp_path)
    for path in ("/api/stream/jobs", "/api/stream/videos", "/api/stream/processed/list", "/api/events"):
        assert str(tmp_path) not in client.get(path).text


def test_reprocessing_starts_clean_and_people_are_not_merged_across_runs(client, tmp_path):
    process(client, tmp_path)
    run(client, "lab.mp4")
    first, second = client.get("/api/events").json()["events"]
    assert first["start_frame"] == second["start_frame"] == 3
    assert first["person_id"] != second["person_id"]
    assert client.get("/api/persons").json()["total"] == 2


@pytest.mark.parametrize("script,expected", [
    (lambda n: None if n == 10 else GOGGLES, 1),  # one empty frame does not split an event
    (lambda n: GOGGLES if n == 10 else None, 0),  # one false positive does not open one
])
def test_one_frame_errors(client, tmp_path, monkeypatch, script, expected):
    install(monkeypatch, script)
    assert process(client, tmp_path)["unique_events"] == expected


def test_new_events_are_pushed_over_the_websocket(client, tmp_path):
    with client.websocket_connect("/api/ws") as ws:
        process(client, tmp_path)
        alert = ws.receive_json()
    assert alert["missing_ppe"] == [GOGGLES] and alert["type"] == "violation"
    assert client.get(f"/api/events/{alert['event_id']}").status_code == 200


def test_sources_do_not_share_state(monkeypatch):
    """Two interleaved sources each see what they would see alone."""
    pipeline = install(monkeypatch)
    results = [pipeline.process_frame(FRAME, source) for _ in range(5) for source in ("a", "b")]
    for offset in (0, 1):
        own = results[offset::2]
        assert [r["frame_number"] for r in own] == [1, 2, 3, 4, 5]
        assert [r["persons"][0]["track_id"] for r in own] == [1] * 5
        assert [bool(r["violations"]) for r in own] == [False, False, True, True, True]


def test_concurrent_sources_never_call_the_models_at_once(monkeypatch):
    pipeline = install(monkeypatch)
    errors = []

    def work(source):
        try:
            for _ in range(20):
                pipeline.process_frame(FRAME, source)
        except AssertionError as exc:
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(s,)) for s in "abc"]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert errors == []


@pytest.mark.parametrize("fps,expected", [(30, 100), (29.97, 100), (25, 100), (24, 100), (10, 100), (5, 50), (0, 300)])
def test_sampling_keeps_real_time_speed(fps, expected):
    """10 s of video gives 100 frames at 10 fps, whatever the source rate."""
    frames = round(10 * fps) or 300
    assert abs(sum(is_sampled(i, fps, 10) for i in range(frames)) - expected) <= 1


class FakeCamera:
    def __init__(self):
        self.count, self.released = 0, False

    def isOpened(self):
        return True

    def read(self):
        time.sleep(0.005)
        self.count += 1
        return True, np.full_like(FRAME, self.count % 250)

    def release(self):
        self.released = True


async def read_parts(stream, count):
    return [await anext(stream) for _ in range(count)]


async def test_live_viewers_share_one_camera_and_events_close_when_the_last_leaves(app_db, monkeypatch):
    await database.init_db()
    pipeline = install(monkeypatch)
    cameras = []
    session = LiveSession(lambda: cameras.append(FakeCamera()) or cameras[-1])
    loop = asyncio.get_running_loop()
    viewers = [await asyncio.to_thread(session.acquire, pipeline, loop, 50, 2) for _ in range(2)]
    streams = [generate_live_stream(session, viewer, pipeline, 60) for viewer in viewers]
    assert len(cameras) == 1

    first = await read_parts(streams[0], 40)
    await read_parts(streams[1], 5)
    assert len(set(first)) == 40  # every part is a new camera frame, not a repeat of the last result

    await asyncio.to_thread(session.release, viewers[0])
    await asyncio.to_thread(session.release, viewers[0])  # leaving twice does not count twice
    assert session.running and not cameras[0].released

    await asyncio.to_thread(session.release, viewers[1])
    assert cameras[0].released and not session.running
    async with database.async_session() as db:
        [event] = (await db.execute(select(ComplianceEvent))).scalars().all()
    assert event.is_ongoing is False and event.missing_ppe == [GOGGLES]


async def test_viewer_of_a_dead_camera_cannot_close_the_next_session(app_db, monkeypatch):
    await database.init_db()
    pipeline, loop = install(monkeypatch), asyncio.get_running_loop()
    cameras = [FakeCamera(), FakeCamera()]
    opened = iter(cameras)
    session = LiveSession(lambda: next(opened))
    first = await asyncio.to_thread(session.acquire, pipeline, loop, 50, 2)
    cameras[0].read = lambda: (False, None)
    while session.running:
        await asyncio.sleep(0.01)
    second = await asyncio.to_thread(session.acquire, pipeline, loop, 50, 2)
    await asyncio.to_thread(session.release, first)
    assert session.watching(second) and not session.watching(first)
    await asyncio.to_thread(session.release, second)
    assert cameras[1].released


async def test_camera_closes_when_the_client_left_before_the_first_frame(app_db, monkeypatch):
    await database.init_db()
    pipeline, camera = install(monkeypatch), FakeCamera()
    session = LiveSession(lambda: camera)
    viewer = await asyncio.to_thread(session.acquire, pipeline, asyncio.get_running_loop(), 50, 2)

    async def receive():
        return {"type": "http.disconnect"}

    async def send(message):
        raise OSError("client is gone")

    with contextlib.suppress(Exception):
        await LiveFeedResponse(session, viewer, pipeline, 60)({"type": "http"}, receive, send)
    for _ in range(100):
        if camera.released:
            break
        await asyncio.sleep(0.05)
    assert camera.released


async def test_camera_that_cannot_open_is_reported(monkeypatch):
    class Closed(FakeCamera):
        def isOpened(self):
            return False

    session = LiveSession(Closed)
    assert not await asyncio.to_thread(session.acquire, install(monkeypatch), None, 3, 2)
    assert not session.running


def test_live_feed_returns_503_without_a_camera(client, monkeypatch):
    class Closed(FakeCamera):
        def isOpened(self):
            return False

    monkeypatch.setattr(stream, "live_session", LiveSession(Closed))
    assert client.get("/api/stream/live/feed").status_code == 503
