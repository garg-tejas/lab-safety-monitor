"""
Video upload and processing endpoints for recorded video analysis.
Includes annotated video generation for frontend display.
"""

import asyncio
import logging
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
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
from ...core.model_status import ModelUnavailableError
from ...core.paths import resolve_video, safe_video_name
from ...services.persistence import PersistenceManager

logger = logging.getLogger(__name__)


def convert_numpy_types(obj):
    """Recursively convert numpy types to Python native types for JSON serialization."""
    if isinstance(obj, dict):
        return {k: convert_numpy_types(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.bool_):
        return bool(obj)
    else:
        return obj


class ProcessVideoRequest(BaseModel):
    video_path: str


router = APIRouter(prefix="/stream", tags=["video"])


class VideoProcessingManager:
    """Manages video processing jobs."""

    def __init__(self):
        self.jobs: Dict[str, Dict[str, Any]] = {}

    def create_job(self, video_path: str, filename: str) -> str:
        """Create a new processing job, evicting the oldest finished jobs beyond the cap."""
        finished = [j for j, v in self.jobs.items() if v["status"] in ("completed", "failed")]
        for old in finished[: max(0, len(self.jobs) - settings.MAX_RETAINED_JOBS + 1)]:
            del self.jobs[old]
        job_id = str(uuid.uuid4())
        self.jobs[job_id] = {
            "id": job_id,
            "video_path": str(video_path),
            "filename": str(filename),
            "status": "pending",
            "progress": 0,
            "total_frames": 0,
            "processed_frames": 0,
            "violations_count": 0,
            "persons_count": 0,
            "unique_events": 0,  # Deduplicated event count
            "error": None,
            "output_video": None,  # Path to annotated video
        }
        return job_id

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Get job status."""
        job = self.jobs.get(job_id)
        if job:
            return convert_numpy_types(job)
        return None

    def update_job(self, job_id: str, **kwargs):
        """Update job status."""
        if job_id in self.jobs:
            # Convert numpy types to native Python types
            converted_kwargs = convert_numpy_types(kwargs)
            self.jobs[job_id].update(converted_kwargs)

    def list_jobs(self) -> List[Dict[str, Any]]:
        """List all jobs."""
        return [convert_numpy_types(job) for job in self.jobs.values()]


processing_manager = VideoProcessingManager()


@router.post("/upload")
async def upload_video(file: UploadFile = File(...)):
    """Upload a video file for processing."""
    try:
        name = safe_video_name(file.filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    settings.VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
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
            "path": str(video_path),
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
    job_id = processing_manager.create_job(str(path), path.name)

    # Start background processing
    background_tasks.add_task(process_video_task, job_id, str(path))

    return {
        "message": "Processing started",
        "job_id": job_id,
        "video_path": str(path),
    }


_job_lock = asyncio.Lock()


async def process_video_task(job_id: str, video_path: str):
    """Run jobs one at a time: the shared pipeline holds per-video temporal state."""
    async with _job_lock:
        await _run_job(job_id, video_path)


async def _run_job(job_id: str, video_path: str):
    """Process a video into an annotated output and deduplicated events."""
    processing_manager.update_job(job_id, status="processing")

    pipeline = get_pipeline()
    try:
        pipeline.initialize()
    except ModelUnavailableError as exc:
        processing_manager.update_job(job_id, status="failed", error=str(exc))
        return
    processing_manager.update_job(job_id, inference_mode=pipeline.status()["inference_mode"])

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        processing_manager.update_job(
            job_id, status="failed", error=f"Could not open video: {video_path}"
        )
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_skip = max(1, int(video_fps / settings.FRAME_SAMPLE_RATE))

    processing_manager.update_job(job_id, total_frames=total_frames)

    cap.release()

    # Setup output video writer for annotated frames
    output_dir = settings.PROCESSED_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    input_filename = Path(video_path).stem
    output_filename = f"{input_filename}_annotated_{job_id[:8]}.mp4"
    output_path = output_dir / output_filename

    # Use mp4v codec for compatibility
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    output_fps = min(settings.FRAME_SAMPLE_RATE, video_fps)
    video_writer = cv2.VideoWriter(
        str(output_path), fourcc, output_fps, (frame_width, frame_height)
    )

    processed_count = 0
    total_unique_events = 0
    unique_persons = set()

    frames = pipeline.process_video(video_path)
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
                    result["video_source"] = video_path

                    annotated_frame = result.get("annotated_frame")
                    if annotated_frame is not None and video_writer.isOpened():
                        video_writer.write(annotated_frame)

                    persist_result = await persistence.persist_frame_results(result, annotated_frame)
                    total_unique_events += persist_result.get("created_events", 0)

                    for person in result.get("persons", []):
                        if person.get("person_id"):
                            unique_persons.add(person["person_id"])

                    progress = int((processed_count * frame_skip / total_frames) * 100) if total_frames else 0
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
                    await persistence.finalize_video_processing(video_path)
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
    processing_manager.update_job(
        job_id,
        status="completed",
        progress=100,
        violations_count=total_unique_events,
        unique_events=total_unique_events,
        output_video=str(output_path) if output_path.exists() else None,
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
    for ext in ["*.mp4", "*.avi", "*.mov", "*.mkv", "*.webm"]:
        for path in settings.VIDEOS_DIR.glob(ext):
            videos.append(
                {
                    "filename": path.name,
                    "path": str(path),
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

    video_path.unlink()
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
                "path": str(path),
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

    output_video = job.get("output_video")
    if not output_video or not Path(output_video).exists():
        raise HTTPException(
            status_code=404,
            detail="Processed video not found. It may have been deleted.",
        )

    return FileResponse(
        output_video, media_type="video/mp4", filename=Path(output_video).name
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

    output_video = job.get("output_video")
    if not output_video or not Path(output_video).exists():
        raise HTTPException(status_code=404, detail="Processed video not found.")

    async def generate_frames():
        """Generate MJPEG frames from the processed video."""
        cap = cv2.VideoCapture(output_video)
        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                # Encode frame as JPEG
                _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                frame_bytes = jpeg.tobytes()

                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                )

                # Control playback speed (roughly 10 FPS)
                await asyncio.sleep(0.1)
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

    output_video = job.get("output_video")
    if output_video and Path(output_video).exists():
        Path(output_video).unlink()
        processing_manager.update_job(job_id, output_video=None)
        return {"message": f"Deleted processed video for job {job_id}"}

    return {"message": "No processed video to delete"}


@router.get("/debug/{job_id}")
async def get_debug_info(job_id: str):
    """
    Get debug information for a processing job.

    Returns model status, configuration, and detection statistics.
    """
    job = processing_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")

    pipeline = get_pipeline()

    # Get detector info
    detector = pipeline.detector
    detector_info = {
        **pipeline.status(),
        "type": type(detector).__name__,
        "initialized": detector._initialized
        if hasattr(detector, "_initialized")
        else False,
    }

    # Get YOLOv11 detector info if available
    yolov11_info = {}
    if hasattr(detector, "ppe_detector"):
        ppe_detector = detector.ppe_detector
        if ppe_detector:
            yolov11_info = {
                "model_type": ppe_detector.model_type,
                "model_loaded": ppe_detector.model is not None,
                "device": ppe_detector.device,
                "confidence_threshold": ppe_detector.confidence_threshold,
                "violation_threshold": getattr(
                    ppe_detector, "violation_threshold", None
                ),
                "model_path": str(settings.YOLOV11_MODEL_PATH)
                if settings.YOLOV11_MODEL_PATH
                else None,
            }

    # Get configuration
    config_info = {
        "detection_confidence_threshold": settings.DETECTION_CONFIDENCE_THRESHOLD,
        "violation_confidence_threshold": getattr(
            settings, "VIOLATION_CONFIDENCE_THRESHOLD", 0.3
        ),
        "containment_threshold": getattr(settings, "MASK_CONTAINMENT_THRESHOLD", 0.3),
        "temporal_min_frames": getattr(settings, "TEMPORAL_VIOLATION_MIN_FRAMES", 2),
        "required_ppe": settings.REQUIRED_PPE,
    }

    # Get job statistics
    job_stats = {
        "status": job.get("status"),
        "progress": job.get("progress", 0),
        "processed_frames": job.get("processed_frames", 0),
        "total_frames": job.get("total_frames", 0),
        "violations_count": job.get("violations_count", 0),
        "persons_count": job.get("persons_count", 0),
    }

    return {
        "job_id": job_id,
        "job_stats": job_stats,
        "detector_info": detector_info,
        "yolov11_info": yolov11_info,
        "config": config_info,
        "pipeline_stats": pipeline.get_stats(),
    }


@router.get("/live/feed")
async def live_webcam_feed():
    """
    MJPEG stream from webcam with real-time detection annotations.

    This endpoint provides a live video feed from the default webcam (index 0)
    with real-time PPE detection and violation overlays. The stream uses MJPEG
    format for browser compatibility.

    Performance optimizations:
    - Async processing: Decouples frame capture from ML processing
    - Configurable FPS: Display at high FPS, process at low FPS
    - Result caching: Shows cached detections on skipped frames
    - Smart frame dropping: Prevents queue buildup

    Returns:
        StreamingResponse with MJPEG video stream
    """
    from ...ml.stream_processor import generate_live_stream

    # Initialize pipeline
    pipeline = get_pipeline()
    try:
        pipeline.initialize()
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    # Open webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        # Send error frame
        async def error_frame_generator():
            error_frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(
                error_frame,
                "Webcam not available",
                (50, 240),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2,
            )
            _, buffer = cv2.imencode(".jpg", error_frame)
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
            )

        return StreamingResponse(
            error_frame_generator(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    # Use async stream processor with configured settings
    stream_gen = generate_live_stream(
        cap=cap,
        pipeline=pipeline,
        display_fps=settings.LIVE_STREAM_DISPLAY_FPS,
        process_fps=settings.LIVE_STREAM_PROCESS_FPS,
        queue_size=settings.LIVE_STREAM_QUEUE_SIZE,
        interpolate=settings.LIVE_STREAM_INTERPOLATE,
    )

    return StreamingResponse(
        stream_gen, media_type="multipart/x-mixed-replace; boundary=frame"
    )
