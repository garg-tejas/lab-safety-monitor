"""
Video upload and processing endpoints for recorded video analysis.
Includes annotated video generation for frontend display.
"""

import asyncio
import logging
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
from fastapi import (
    APIRouter,
    BackgroundTasks,
    File,
    HTTPException,
    UploadFile,
)
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from ...core.config import settings
from ...core.database import async_session
from ...ml.pipeline import get_pipeline
from ...ml.stream_processor import LiveFeedResponse, live_session
from ...core.model_status import ModelUnavailableError
from ...core.paths import VIDEO_EXTENSIONS, resolve_video, safe_video_name
from ...services.persistence import PersistenceManager

logger = logging.getLogger(__name__)


class ProcessVideoRequest(BaseModel):
    video_path: str


router = APIRouter(prefix="/stream", tags=["video"])


class VideoProcessingManager:
    """Manages video processing jobs."""

    def __init__(self):
        self.jobs: Dict[str, Dict[str, Any]] = {}

    def create_job(self, filename: str) -> str:
        """Create a new processing job, evicting the oldest finished jobs beyond the cap."""
        finished = [j for j, v in self.jobs.items() if v["status"] in ("completed", "failed")]
        for old in finished[: max(0, len(self.jobs) - settings.MAX_RETAINED_JOBS + 1)]:
            del self.jobs[old]
        job_id = str(uuid.uuid4())
        self.jobs[job_id] = {
            "id": job_id,
            "video_path": str(filename),
            "filename": str(filename),
            "status": "pending",
            "progress": 0,
            "total_frames": 0,
            "processed_frames": 0,
            "violations_count": 0,
            "persons_count": 0,
            "unique_events": 0,  # Deduplicated event count
            "error": None,
            "output_video": None,  # File name in PROCESSED_DIR
        }
        return job_id

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        return self.jobs.get(job_id)

    def update_job(self, job_id: str, **kwargs):
        if job_id in self.jobs:
            self.jobs[job_id].update(kwargs)

    def jobs_for(self, filename: str) -> List[Dict[str, Any]]:
        return [job for job in self.jobs.values() if job["filename"] == filename]

    def list_jobs(self) -> List[Dict[str, Any]]:
        return list(self.jobs.values())


processing_manager = VideoProcessingManager()


def _output_path(job: Dict[str, Any]) -> Optional[Path]:
    path = settings.PROCESSED_DIR / job["output_video"] if job.get("output_video") else None
    return path if path and path.exists() else None


@router.post("/upload")
async def upload_video(file: UploadFile = File(...)):
    """Upload a video file for processing."""
    try:
        name = safe_video_name(file.filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    settings.VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    # Never replace an earlier upload: a job may be reading it and events refer to it by name.
    if (settings.VIDEOS_DIR / name).exists():
        name = f"{Path(name).stem}_{uuid.uuid4().hex[:8]}{Path(name).suffix}"
    video_path = settings.VIDEOS_DIR / name
    limit = settings.MAX_UPLOAD_MB * 1024 * 1024
    written = 0
    try:
        with open(video_path, "wb") as f:
            while chunk := await file.read(1024 * 1024):
                written += len(chunk)
                if written > limit:
                    raise HTTPException(
                        status_code=413, detail=f"Upload exceeds {settings.MAX_UPLOAD_MB} MB"
                    )
                f.write(chunk)
    except HTTPException:
        video_path.unlink(missing_ok=True)
        raise

    return JSONResponse(
        {
            "message": "Video uploaded successfully",
            "filename": name,
        }
    )


@router.post("/process")
async def start_video_processing(
    request: ProcessVideoRequest,
    background_tasks: BackgroundTasks,
):
    """
    Start processing an uploaded video.

    Returns a job_id that can be used to track progress.
    """
    try:
        path = resolve_video(settings.VIDEOS_DIR, request.video_path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Video not found: {request.video_path}")

    # Create processing job
    job_id = processing_manager.create_job(path.name)

    # Start background processing
    background_tasks.add_task(process_video_task, job_id, str(path))

    return {
        "message": "Processing started",
        "job_id": job_id,
        "video_path": path.name,
    }


_job_lock = asyncio.Lock()


def _transcode_for_browsers(path: Path) -> None:
    """OpenCV writes MPEG-4 Part 2, which browsers do not play. Convert to H.264 if ffmpeg is installed."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None or not path.exists():
        return
    converted = path.with_suffix(".h264.mp4")
    command = [ffmpeg, "-v", "error", "-y", "-i", str(path), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"]
    command += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(converted)]
    if subprocess.run(command, check=False).returncode == 0:
        converted.replace(path)
    else:
        converted.unlink(missing_ok=True)


async def process_video_task(job_id: str, video_path: str):
    """Run jobs one at a time so they do not compete for the GPU."""
    async with _job_lock:
        await _run_job(job_id, video_path)


async def _run_job(job_id: str, video_path: str):
    """Process a video into an annotated output and deduplicated events."""
    processing_manager.update_job(job_id, status="processing")

    pipeline = get_pipeline()
    try:
        await asyncio.to_thread(pipeline.initialize)
    except ModelUnavailableError as exc:
        processing_manager.update_job(job_id, status="failed", error=str(exc))
        return
    processing_manager.update_job(job_id, inference_mode=pipeline.status()["inference_mode"])

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        processing_manager.update_job(
            job_id, status="failed", error="Could not open the video file"
        )
        return

    total_frames = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))  # negative when the container has none
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source = Path(video_path).name

    processing_manager.update_job(job_id, total_frames=total_frames)

    cap.release()

    # Setup output video writer for annotated frames
    output_dir = settings.PROCESSED_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    input_filename = Path(video_path).stem
    output_filename = f"{input_filename}_annotated_{job_id[:8]}.mp4"
    output_path = output_dir / output_filename

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    output_fps = min(settings.FRAME_SAMPLE_RATE, video_fps) if video_fps > 0 else settings.FRAME_SAMPLE_RATE
    video_writer = cv2.VideoWriter(
        str(output_path), fourcc, output_fps, (frame_width, frame_height)
    )

    processed_count = 0
    total_unique_events = 0
    unique_persons = set()

    frames = pipeline.process_video(video_path, source=source)
    done = object()
    failure: Optional[str] = None
    try:
        async with async_session() as session:
            persistence = PersistenceManager(session)
            try:
                while True:
                    # Inference is blocking CPU/GPU work; keep it off the event loop.
                    result = await asyncio.to_thread(next, frames, done)
                    if result is done:
                        break
                    processed_count += 1

                    annotated_frame = result.get("annotated_frame")
                    if annotated_frame is not None and video_writer.isOpened():
                        video_writer.write(annotated_frame)

                    persist_result = await persistence.persist_frame_results(result, annotated_frame)
                    total_unique_events += persist_result.get("created_events", 0)

                    for merge in result.get("merged_persons", []):
                        unique_persons.discard(merge["from"])
                    for person in result.get("persons", []):
                        if person["track_state"] == "confirmed":
                            unique_persons.add(person["person_id"])

                    progress = int((result["video_frame_idx"] / total_frames) * 100) if total_frames else 0
                    processing_manager.update_job(
                        job_id,
                        processed_frames=processed_count,
                        progress=min(progress, 99),
                        violations_count=total_unique_events,
                        unique_events=total_unique_events,
                        persons_count=len(unique_persons),
                    )
            finally:
                # Close whatever is still open, whether the job finished or failed.
                if pipeline.status()["inference_mode"] != "mock":
                    await persistence.finalize_video_processing(source)
    except ModelUnavailableError as exc:
        failure = str(exc)
    except Exception as exc:
        logger.exception("Video job %s failed", job_id)
        failure = f"{type(exc).__name__}: {exc}"[:300]
    finally:
        frames.close()
        video_writer.release()

    if failure:
        processing_manager.update_job(job_id, status="failed", error=failure)
        return
    await asyncio.to_thread(_transcode_for_browsers, output_path)
    processing_manager.update_job(
        job_id,
        status="completed",
        progress=100,
        violations_count=total_unique_events,
        unique_events=total_unique_events,
        output_video=output_path.name if output_path.exists() else None,
    )


@router.get("/jobs")
async def list_processing_jobs():
    """List all processing jobs."""
    return {"jobs": processing_manager.list_jobs()}


@router.get("/jobs/{job_id}")
async def get_job_status(job_id: str):
    """Get status of a specific processing job."""
    job = processing_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return job


@router.get("/videos")
async def list_uploaded_videos():
    """List all uploaded videos."""
    settings.VIDEOS_DIR.mkdir(parents=True, exist_ok=True)

    videos = []
    for path in sorted(settings.VIDEOS_DIR.iterdir()):
        if path.suffix.lower() in VIDEO_EXTENSIONS:
            videos.append(
                {
                    "filename": path.name,
                    "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
                }
            )

    return {"videos": videos}


@router.delete("/videos/{filename}")
async def delete_video(filename: str):
    """Delete an uploaded video."""
    try:
        video_path = resolve_video(settings.VIDEOS_DIR, filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Video not found: {filename}")

    if any(job["status"] in ("pending", "processing") for job in processing_manager.jobs_for(video_path.name)):
        raise HTTPException(status_code=409, detail=f"{filename} is being processed")
    video_path.unlink()
    # A later upload may get this name, and must not inherit these results.
    for job in processing_manager.jobs_for(video_path.name):
        del processing_manager.jobs[job["id"]]
    return {"message": f"Deleted {filename}"}


@router.get("/status")
async def get_processing_status():
    """Get overall processing status."""
    active_jobs = [
        j for j in processing_manager.list_jobs() if j["status"] == "processing"
    ]
    return {
        "active_jobs": len(active_jobs),
        "total_jobs": len(processing_manager.jobs),
    }


@router.get("/processed/list")
async def list_processed_videos():
    """List all processed/annotated videos."""
    processed_dir = settings.PROCESSED_DIR
    if not processed_dir.exists():
        return {"videos": []}

    videos = []
    for path in processed_dir.glob("*.mp4"):
        videos.append(
            {
                "filename": path.name,
                "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
            }
        )

    return {"videos": videos}


@router.get("/processed/{job_id}")
async def get_processed_video(job_id: str):
    """
    Get the annotated/processed video for a completed job.

    Returns the video file with bounding boxes and detection overlays.
    """
    job = processing_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")

    if job["status"] != "completed":
        raise HTTPException(
            status_code=400, detail=f"Job not completed. Status: {job['status']}"
        )

    output_video = _output_path(job)
    if output_video is None:
        raise HTTPException(
            status_code=404,
            detail="Processed video not found. It may have been deleted.",
        )

    return FileResponse(
        output_video, media_type="video/mp4", filename=output_video.name
    )


@router.get("/processed/{job_id}/stream")
async def stream_processed_video(job_id: str):
    """
    Stream the annotated video as MJPEG for real-time display.

    This is useful for displaying the processed video frame-by-frame in the browser.
    """
    job = processing_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")

    if job["status"] != "completed":
        raise HTTPException(
            status_code=400, detail=f"Job not completed. Status: {job['status']}"
        )

    output_video = _output_path(job)
    if output_video is None:
        raise HTTPException(status_code=404, detail="Processed video not found.")

    def next_jpeg(cap) -> Optional[bytes]:
        ok, frame = cap.read()
        return cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes() if ok else None

    async def generate_frames():
        """Generate MJPEG frames from the processed video."""
        cap = cv2.VideoCapture(str(output_video))
        try:
            delay = 1 / (cap.get(cv2.CAP_PROP_FPS) or settings.FRAME_SAMPLE_RATE)
            while True:
                started = time.monotonic()
                frame_bytes = await asyncio.to_thread(next_jpeg, cap)
                if frame_bytes is None:
                    break
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                )

                await asyncio.sleep(max(0.0, delay - (time.monotonic() - started)))
        finally:
            cap.release()

    return StreamingResponse(
        generate_frames(), media_type="multipart/x-mixed-replace; boundary=frame"
    )


@router.delete("/processed/{job_id}")
async def delete_processed_video(job_id: str):
    """Delete a processed video."""
    job = processing_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")

    output_video = _output_path(job)
    if output_video:
        output_video.unlink()
        processing_manager.update_job(job_id, output_video=None)
        return {"message": f"Deleted processed video for job {job_id}"}

    return {"message": "No processed video to delete"}


@router.get("/live/feed")
async def live_webcam_feed():
    """MJPEG stream of the server's camera (index 0) with the latest detections drawn on it.

    All viewers share one camera and one inference worker.
    """
    pipeline = get_pipeline()
    try:
        await asyncio.to_thread(pipeline.initialize)
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    viewer = await asyncio.to_thread(
        live_session.acquire,
        pipeline,
        asyncio.get_running_loop(),
        settings.LIVE_STREAM_PROCESS_FPS,
        settings.LIVE_STREAM_QUEUE_SIZE,
    )
    if viewer is None:
        raise HTTPException(status_code=503, detail="Webcam not available")
    return LiveFeedResponse(live_session, viewer, pipeline, settings.LIVE_STREAM_DISPLAY_FPS)
