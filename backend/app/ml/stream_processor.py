"""Live feed: one camera and one inference worker, shared by all viewers.

Three rates are decoupled. A capture thread keeps only the newest frame, a worker runs
the pipeline at `process_fps`, and each viewer gets the newest frame with the latest
result drawn on it at `display_fps`.
"""

import asyncio
import itertools
import logging
import time
from queue import Empty, Full, Queue
from threading import Lock, Thread
from typing import Any, Callable, Dict, Optional, Set, Tuple

import cv2
import numpy as np
from fastapi.responses import StreamingResponse

from ..core.database import async_session
from ..services.persistence import PersistenceManager

logger = logging.getLogger(__name__)

LIVE_SOURCE = "webcam"


class StreamProcessor:
    """Runs the pipeline on submitted frames in a worker thread, dropping the oldest under load."""

    def __init__(
        self,
        pipeline,
        source: str = LIVE_SOURCE,
        queue_size: int = 2,
        loop: Optional[asyncio.AbstractEventLoop] = None,
    ):
        self.pipeline = pipeline
        self.source = source
        self.loop = loop  # the app's event loop: the DB engine and WebSockets belong to it
        self.frame_queue: Queue = Queue(maxsize=queue_size)
        self.result_cache: Optional[Dict[str, Any]] = None
        self.result_lock = Lock()
        self.worker_thread: Optional[Thread] = None
        self.running = False
        self._persisted = False

    def start(self) -> None:
        self.running = True
        self.worker_thread = Thread(target=self._processing_worker, daemon=True, name="live-inference")
        self.worker_thread.start()

    def stop(self) -> None:
        """Stop and wait. Blocking: never call this from the event loop."""
        self.running = False
        if self.worker_thread:
            self.worker_thread.join(timeout=30)

    def _run_async(self, coroutine) -> None:
        if self.loop is None:
            asyncio.run(coroutine)
        else:
            asyncio.run_coroutine_threadsafe(coroutine, self.loop).result(timeout=30)

    def _processing_worker(self) -> None:
        while self.running:
            try:
                frame = self.frame_queue.get(timeout=0.5)
            except Empty:
                continue
            try:
                result = self.pipeline.process_frame(frame, video_source=self.source)
            except Exception as exc:
                logger.exception("Live inference failed")
                # Never keep showing stale detections after inference fails.
                result = {"persons": [], "violations": [], "inference_mode": "unavailable", "error": str(exc)}
            else:
                try:
                    self._run_async(self._persist(result))
                    self._persisted = True
                except Exception:
                    logger.exception("Could not persist live result")
            with self.result_lock:
                self.result_cache = result
            self.frame_queue.task_done()
        self.pipeline.close_source(self.source)
        if self._persisted:
            try:
                self._run_async(self._finalize())
            except Exception:
                logger.exception("Could not close live events")

    async def _persist(self, result: Dict[str, Any]) -> None:
        async with async_session() as session:
            await PersistenceManager(session).persist_frame_results(result, result.get("annotated_frame"))

    async def _finalize(self) -> None:
        async with async_session() as session:
            await PersistenceManager(session).finalize_video_processing(self.source)

    def submit_frame(self, frame: np.ndarray) -> None:
        """Queue a frame; if the queue is full, replace the oldest one."""
        while True:
            try:
                self.frame_queue.put_nowait(frame)
                return
            except Full:
                try:
                    self.frame_queue.get_nowait()
                    self.frame_queue.task_done()
                except Empty:
                    pass

    def latest_result(self) -> Dict[str, Any]:
        with self.result_lock:
            return self.result_cache or {"persons": []}


class LiveSession:
    """The shared camera. Opens for the first viewer and closes after the last one."""

    def __init__(self, open_camera: Callable[[], Any] = lambda: cv2.VideoCapture(0)):
        self._open_camera = open_camera
        self._lock = Lock()
        self._viewers: Set[int] = set()
        self._viewer_ids = itertools.count(1)
        self._capture: Optional[Any] = None
        self._thread: Optional[Thread] = None
        self._running = False
        self._frame: Optional[Tuple[int, np.ndarray]] = None
        self._processor: Optional[StreamProcessor] = None

    def acquire(self, pipeline, loop, process_fps: float, queue_size: int) -> Optional[int]:
        """Join the session. Returns a viewer ID, or None if the camera cannot be opened. Blocking."""
        with self._lock:
            viewer = next(self._viewer_ids)
            if self._running:
                self._viewers.add(viewer)
                return viewer
            self._close()  # the previous capture ended by itself, e.g. the camera was unplugged
            capture = self._open_camera()
            if not capture.isOpened():
                capture.release()
                return None
            self._capture, self._frame, self._viewers, self._running = capture, None, {viewer}, True
            self._processor = StreamProcessor(pipeline, queue_size=queue_size, loop=loop)
            self._processor.start()
            self._thread = Thread(target=self._capture_loop, args=(process_fps,), daemon=True, name="live-capture")
            self._thread.start()
            return viewer

    def release(self, viewer: int) -> None:
        """Leave the session; the last viewer closes the camera and the open events. Blocking.

        A viewer of an earlier session, whose camera died, has no say in the current one.
        """
        with self._lock:
            if viewer in self._viewers:
                self._viewers.remove(viewer)
                if not self._viewers:
                    self._close()

    def watching(self, viewer: int) -> bool:
        return self._running and viewer in self._viewers

    def _close(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=10)
        if self._processor:
            self._processor.stop()
        if self._capture:
            self._capture.release()
        self._thread = self._processor = self._capture = None

    def _capture_loop(self, process_fps: float) -> None:
        interval, due, sequence = 1.0 / max(process_fps, 0.1), 0.0, 0
        while self._running:
            ok, frame = self._capture.read()
            if not ok:
                self._running = False
                break
            sequence += 1
            self._frame = (sequence, frame)
            now = time.monotonic()
            if now >= due:
                self._processor.submit_frame(frame)
                due = now + interval

    def render(self, pipeline, after: int) -> Optional[Tuple[int, bytes]]:
        """JPEG of the newest frame with the latest detections, or None if there is no newer frame."""
        current, processor = self._frame, self._processor
        if current is None or processor is None or current[0] <= after:
            return None
        sequence, frame = current
        ok, buffer = cv2.imencode(
            ".jpg", pipeline.annotate(frame, processor.latest_result()), [cv2.IMWRITE_JPEG_QUALITY, 85]
        )
        return (sequence, buffer.tobytes()) if ok else None

    @property
    def running(self) -> bool:
        return self._running


live_session = LiveSession()


async def generate_live_stream(session: LiveSession, viewer: int, pipeline, display_fps: float):
    """MJPEG parts for one viewer."""
    interval, sent = 1.0 / display_fps, 0
    while session.watching(viewer):
        started = time.monotonic()
        rendered = await asyncio.to_thread(session.render, pipeline, sent)
        if rendered:
            sent, jpeg = rendered
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
        await asyncio.sleep(max(0.001, interval - (time.monotonic() - started)))


class LiveFeedResponse(StreamingResponse):
    """Releases the viewer when the response ends, even if the client left before the first frame."""

    def __init__(self, session: LiveSession, viewer: int, pipeline, display_fps: float):
        super().__init__(
            generate_live_stream(session, viewer, pipeline, display_fps),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )
        self.release = lambda: session.release(viewer)

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            # Closing joins threads that need this event loop, and this task may be cancelled,
            # so it is handed to a thread instead of awaited.
            Thread(target=self.release, daemon=True, name="live-release").start()
