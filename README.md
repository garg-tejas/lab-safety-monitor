# SentinelVision

Real-time PPE compliance monitoring. A hybrid vision pipeline feeds a temporal state machine that turns noisy per-frame detections into stable, deduplicated violation events with start/end frames, duration and an evidence snapshot.

FastAPI (async) · SQLAlchemy · YOLOv11 + YOLOv8 + SAM3 · InsightFace · Next.js 16 · WebSockets + MJPEG

![SentinelVision Demo](.github/assets/demo.gif)

Live demo: https://lab-safety-monitor.vercel.app/ (prerecorded feeds, no webcam)

## Pipeline

```
frames ─► person detect + track ─► PPE / violation detect ─► mask-based association
      ─► temporal filter (EMA + hysteresis) ─► event dedup ─► persistence ─► WebSocket + dashboard
```

| Stage | Implementation |
| --- | --- |
| Person detection and tracking | YOLOv8 with native tracking; a Kalman-filter tracker with Hungarian assignment and tentative/confirmed track states |
| PPE and violations | Custom YOLOv11 detector with 12 classes: goggles, mask, lab coat, gloves, head mask, their `no_*` counterparts, drinking and eating; multi-scale inference with NMS merge |
| Association | SAM3 person masks (SAM2 fallback); PPE is assigned to a person by mask containment instead of box overlap, which cuts mix-ups between adjacent people |
| Identity | InsightFace (ArcFace) embeddings in a cosine-similarity gallery, persisted per person |
| Temporal filtering | Per-track sliding window with EMA, mean or max confidence fusion, start threshold, and hysteresis before a violation clears |
| Events | One event per ongoing violation per person and source: start/end frame, duration, missing PPE (union over the event), actions, evidence snapshot |

## Temporal model

Frame-level detections are weak signals under occlusion, so alerts come from state, not frames.

- **Fusion:** `no_<ppe>` confidences are fused over a configurable window (EMA by default, weight on the newest frame). A PPE item counts as missing only when its fused confidence clears a threshold.
- **Hysteresis:** a violation starts after `TEMPORAL_VIOLATION_MIN_FRAMES` and clears only after `TEMPORAL_VIOLATION_MIN_FRAMES_CLEAR` consecutive clean frames, so a one-frame detection dropout does not split an event.
- **Deduplication:** an ongoing violation continues while its missing-PPE set is a subset of, or overlaps at least half with, the active one (occlusion noise); a disjoint set ends the event and opens a new one. Open events are closed when the person becomes compliant, when the track has been absent for `TRACK_IDLE_FRAMES`, and when the video ends or the job fails.
- **Bounded state:** idle tracks are pruned from the filter and the dedup manager, so memory stays flat on long streams.

## Streaming

- Display FPS and ML FPS are decoupled: the MJPEG feed runs at display rate while inference runs at `LIVE_STREAM_PROCESS_FPS` on a worker thread, with cached detections drawn on skipped frames.
- A bounded frame queue drops the oldest frame under load instead of building latency.
- Video jobs run one at a time, with inference on a worker thread so the API stays responsive; uploads stream to disk with a size cap, and filenames are reduced to a basename inside the videos directory.
- Annotated output is written as MP4 and served as a file or an MJPEG replay.

## Inference integrity

Real detector modes fail explicitly: when SAM3, the YOLOv11 weights or InsightFace cannot load or run, nothing is substituted. `/health` reports readiness, inference mode and the actionable error; video jobs end `failed`; the live feed endpoint returns 503.

Demo mode is a separate, labelled path (`DETECTOR_TYPE=mock`): frames are watermarked, results carry `simulated: true`, and simulated people and events are never persisted.

## Offline event evaluation

`backend/eval/` scores saved event intervals without loading any model: maximum-cardinality one-to-one matching at an IoU threshold within clip/subject/label keys, event precision and recall, false alerts per minute over the declared cohort, signed onset differences, and input/evaluator hashes with required provenance fields. It is the harness for raw vs EMA vs EMA+hysteresis comparisons on a fixed annotated cohort. See [backend/eval/README.md](backend/eval/README.md).

## Quality gates

CI runs `ruff` and the backend tests (a CPU-only environment with no model weights), then frontend `eslint --max-warnings 0`, `tsc`, a production build and `pnpm audit --prod`.

The 70 backend tests cover the temporal filter (fusion strategies, hysteresis, window intersection, idle pruning), the dedup state machine, event persistence against SQLite (duration, vanished tracks, finalisation, mock isolation), upload and path-traversal handling, route ordering, the offline evaluator, and the model-availability contract with all model runtimes stubbed.

```bash
cd backend
uv venv && uv pip install -r requirements-ci.txt
.venv/bin/ruff check app eval tests && .venv/bin/pytest -q
```

## Setup

Prerequisites: Python 3.11+, Node.js (see `frontend/.node-version`) with pnpm, `uv`; a CUDA GPU is recommended.

```bash
# backend
cd backend
uv sync
cp .env.example .env
uv run uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# frontend
cd frontend
pnpm install
pnpm dev
```

UI: http://localhost:3000 · API docs: http://localhost:8000/docs

Weights: `backend/weights/sam3/sam3.pt`, `backend/weights/ppe_detector/best.pt`. If CUDA memory is tight, set `MULTI_SCALE_ENABLED=false` or `LIVE_STREAM_PROCESS_FPS=1`.

## Usage

```bash
curl -X POST http://localhost:8000/api/stream/upload -F "file=@lab_demo.mp4"
curl -X POST http://localhost:8000/api/stream/process \
  -H "Content-Type: application/json" -d '{"video_path": "lab_demo.mp4"}'
curl http://localhost:8000/api/stream/jobs
```

Live feed (MJPEG): `GET /api/stream/live/feed`. Events, persons and statistics are under `/api/events`, `/api/persons` and `/api/stats`; live violation notifications arrive over the WebSocket at `/api/ws`.

## Configuration

| Group | Variables |
| --- | --- |
| Policy | `REQUIRED_PPE`, `DETECTION_CONFIDENCE_THRESHOLD`, `VIOLATION_CONFIDENCE_THRESHOLD` |
| Temporal | `TEMPORAL_FUSION_STRATEGY`, `TEMPORAL_EMA_ALPHA`, `TEMPORAL_CONFIDENCE_THRESHOLD`, `TEMPORAL_BUFFER_SIZE`, `TEMPORAL_VIOLATION_MIN_FRAMES[_CLEAR]`, `TRACK_IDLE_FRAMES` |
| Streaming | `LIVE_STREAM_DISPLAY_FPS`, `LIVE_STREAM_PROCESS_FPS`, `LIVE_STREAM_QUEUE_SIZE`, `FRAME_SAMPLE_RATE` |
| Models | `DETECTOR_TYPE`, `USE_SAM3`, `USE_SAM2`, `MULTI_SCALE_ENABLED`, `MULTI_SCALE_FACTORS` |
| Storage | `DATABASE_URL`, `ENABLE_SNAPSHOT_CAPTURE`, `SNAPSHOTS_DIR`, `MAX_UPLOAD_MB`, `MAX_RETAINED_JOBS` |

## Layout

```
backend/app/
  api/routes/   events, persons, stats, stream (upload, jobs, live feed), websocket
  ml/           detectors, tracker, temporal_filter, pipeline, stream_processor, face gallery
  services/     event_service, persistence, deduplication, person_service
  core/         config, database, websocket manager, path safety, model status
backend/eval/   offline event metrics
backend/tests/  pytest suite
frontend/src/   Next.js app router pages and components
```
