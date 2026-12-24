# SentinelVision

Real-time PPE compliance monitoring for labs. A hybrid vision pipeline feeds a temporal state machine that turns noisy per-frame detections into stable, deduplicated violation events with start/end frames, duration and an evidence snapshot. It watches a camera or a recording, tracks each person, and reports **events** instead of frames: who was missing what, from when to when, with a snapshot as evidence.

Object detectors flicker. Alerting on every frame gives dozens of alerts for one missing mask. SentinelVision puts a tracker, exclusive PPE-to-person association and a temporal state machine between the detector and the alert.

FastAPI · async SQLAlchemy · YOLOv11 + YOLOv8 + SAM3 · InsightFace · Next.js 16 · WebSockets · MJPEG

![SentinelVision demo](.github/assets/demo.gif)

[Live dashboard demo](https://lab-safety-monitor.vercel.app/) with sample data and a prerecorded clip. No model runs there.

## How it works

```
frame ─► people (YOLOv8) ─► track (Kalman + Hungarian) ─► identity (InsightFace) ─┐
      ─► PPE and violations (YOLOv11) ─► masks (SAM3) ───────────────────────────┴─► one owner per detection
      ─► EMA + hysteresis per track ─► event deduplication ─► database ─► WebSocket + dashboard
```

| Stage | What it does |
| --- | --- |
| Tracking | A Kalman-filter tracker with Hungarian assignment and tentative/confirmed track states, written in NumPy/SciPy, one per video source. A track must be seen 3 times before it can raise a violation, and prediction carries it through short occlusions. |
| Detection | YOLOv8m finds people. A custom YOLOv11 detector with 12 classes finds goggles, mask, lab coat, gloves, head mask, their `no_*` counterparts, drinking and eating, with multi-scale inference and NMS merge. Classes are read by name from the checkpoint. |
| Identity | InsightFace (ArcFace) embeddings in a cosine-similarity gallery, persisted per person. Someone who leaves and comes back, appears in another video, or returns after a restart is matched back to the same ID, name and event history. |
| Association | SAM3 person masks (SAM2 fallback). PPE is assigned to a person by mask containment instead of box overlap, which cuts mix-ups between adjacent people. Each detection has exactly one owner. If "mask" and "no mask" are both detected, the stronger one is kept. |
| Temporal filter | Per-track sliding window with EMA, mean or max confidence fusion, a start threshold, and hysteresis before a violation clears. A violation opens only with evidence in several frames and closes only after several clean ones. |
| Events | One event per ongoing violation per person and source: start/end frame, video time, duration, missing PPE (union over the event), actions, evidence snapshot |

## Temporal model

Frame-level detections are weak signals under occlusion, so alerts come from state, not frames.

- **Fusion:** `no_<ppe>` confidences are fused over a configurable window (EMA by default, weight on the newest frame). A PPE item counts as missing only when its fused confidence clears a threshold.
- **Hysteresis:** a violation starts after `TEMPORAL_VIOLATION_MIN_FRAMES` and clears only after `TEMPORAL_VIOLATION_MIN_FRAMES_CLEAR` consecutive clean frames, so a one-frame detection dropout does not split an event.
- **Deduplication:** an ongoing violation continues while its missing-PPE set is a subset of, or overlaps at least half with, the active one (occlusion noise); a disjoint set ends the event and opens a new one. Open events are closed when the person becomes compliant, when the track has been absent for `TRACK_IDLE_FRAMES`, and when the video ends or the job fails.
- **Bounded state:** idle tracks are pruned from the filter and the dedup manager, so memory stays flat on long streams.

## Results

**What the temporal filter buys.** Simulated detector noise pushed through the real filter, deduplication and scorer: 40 one-minute clips at 10 fps, 10 seeds, event match at IoU 0.5.

| Detector noise | Method | Precision | Recall | False alerts / min |
| --- | --- | --- | --- | --- |
| Light: 5% missed frames, 1% false | Raw frames | 0.04 | 0.41 | 9.4 |
| | EMA only | 0.05 | 0.41 | 8.2 |
| | **EMA + hysteresis (default)** | **0.85** | **0.99** | **0.2** |
| Moderate: 15% missed, 3% false | Raw frames | 0.00 | 0.03 | 26.1 |
| | EMA only | 0.00 | 0.03 | 22.4 |
| | EMA + hysteresis (default) | 0.39 | 0.94 | 1.5 |
| | EMA + 1 s hysteresis | 1.00 | 1.00 | 0.0 |
| Moderate, in bursts of about 4 frames | EMA + hysteresis (default) | 0.12 | 0.63 | 4.9 |
| | EMA + 1 s hysteresis | 0.42 | 0.96 | 1.4 |

Hysteresis does the work; EMA alone barely moves the numbers. The default window (3 frames) opens events 0.2 s sooner under light noise, while a 1 s window holds up far better under heavier or bursty noise. These figures describe the filter under stated error rates. They are not the accuracy of the system on real video.

**Face matching.** On the 1000 pairs of LFW's DevTest split, the recognizer accepts 94.8% of same-person pairs and none of the 500 different-person pairs at the default threshold of 0.5, which was chosen from this table. LFW is photos of public figures, not lab cameras.

**Speed.** On a 4-core Xeon at 2.8 GHz without a GPU, 474x900 video, 80 frames: person detection takes 449 ms per frame, and tracking, association, filtering and drawing together take 1.3 ms. PPE detection and SAM3 were not measured, so there is no end-to-end FPS figure here. `eval.benchmark` produces one on a machine with the weights.

Raw reports and scripts are in [backend/eval](backend/eval/README.md).

## Engineering notes

- **Per-source state.** Models are shared behind a lock. Tracks, temporal state and frame counts belong to one source, so a live feed and a video job run together without mixing tracks or events. Only the face gallery is shared.
- **Decoupled rates.** Display FPS and ML FPS are decoupled: the MJPEG feed runs at display rate while inference runs at `LIVE_STREAM_PROCESS_FPS` on a worker thread, with cached detections drawn on skipped frames.
- **One camera, many viewers.** Viewers share one capture thread and one inference worker. Every viewer gets fresh frames with the latest detections drawn on top, while a bounded frame queue drops the oldest frame under load instead of building latency. When the last viewer leaves, the camera is released and open events are closed.
- **Responsive API.** Video jobs run one at a time, with inference on a worker thread. Annotated output is written as MP4 and served as a file or an MJPEG replay.
- **Inference integrity.** Real detector modes fail explicitly: when no segmenter, the YOLOv11 weights or InsightFace cannot load or run, no result is made up. `/health` reports readiness, inference mode, the segmenter in use and the actionable error; video jobs end `failed`; the live feed endpoint returns 503. Demo mode is a separate, labelled path (`DETECTOR_TYPE=mock`): frames are watermarked, results carry `simulated: true`, and simulated people and events are never persisted.
- **Access control.** With `API_KEY` set, every `/api` route and the WebSocket require it. Without it, only requests from the same machine are accepted, and unknown browser origins are rejected.
- **Safe uploads.** Uploads stream to disk with a size cap, filenames are reduced to a basename inside the videos directory, and they never overwrite each other.

## Offline event evaluation

`backend/eval/` scores saved event intervals without loading any model: maximum-cardinality one-to-one matching at an IoU threshold within clip/subject/label keys, event precision and recall, false alerts per minute over the declared cohort, signed onset differences, and input/evaluator hashes with required provenance fields. It is the harness for raw vs EMA vs EMA+hysteresis comparisons on a fixed annotated cohort. See [backend/eval/README.md](backend/eval/README.md).

## Quality gates

159 backend tests run in CI without a GPU or model weights. They cover the temporal filter (fusion strategies, hysteresis, window intersection, idle pruning), the tracker, association, the dedup state machine, event persistence against SQLite, upload and path-traversal handling, route ordering, the offline evaluator and the model-availability contract. They also include end-to-end runs of the real app (upload, process, track, filter, store, query, WebSocket alert, snapshot) with scripted detector output, face identity across re-entry, videos and an app restart with scripted faces, a test that calls every API route without a key, and a contract test that runs the SAM3 code against the real Transformers classes with a tiny untrained model. CI also runs `ruff`, frontend `eslint --max-warnings 0`, `tsc`, a production build and `pnpm audit --prod`.

```bash
cd backend
uv venv && uv pip install -r requirements-ci.txt
.venv/bin/ruff check app eval tests && .venv/bin/pytest -q
```

## Setup

You need Python 3.11+, `uv`, Node.js (version in `frontend/.node-version`) and pnpm. A CUDA GPU is recommended.

```bash
# backend
cd backend
uv sync
cp .env.example .env
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000

# frontend
cd frontend
pnpm install
pnpm dev
```

Dashboard: http://localhost:3000 · API docs: http://localhost:8000/docs

| Model | How to get it |
| --- | --- |
| YOLOv8m | Downloads itself on first start |
| PPE detector | Put your checkpoint at `backend/weights/ppe_detector/best.pt` (or `best.onnx`) |
| SAM3 | Accept the licence for [facebook/sam3](https://huggingface.co/facebook/sam3) and set `HF_TOKEN`, or put a copy of the model repository in `backend/weights/sam3/` |
| SAM2 (optional fallback) | Install [sam2](https://github.com/facebookresearch/sam2) and put `sam2.1_hiera_base_plus.pt` in `backend/weights/sam2/`. With neither, set `USE_SAM3=false` and `USE_SAM2=false` to associate by box |
| InsightFace | `buffalo_l` downloads itself on first start. Its pretrained weights are licensed for non-commercial research |

If CUDA memory is tight, set `MULTI_SCALE_ENABLED=false` or `LIVE_STREAM_PROCESS_FPS=1`.

Face embeddings are biometric data. `.env.example` turns recognition on, so get people's consent or set `ENABLE_FACE_RECOGNITION=false`. `DELETE /api/persons/{id}/face` erases one person's embedding.

To try the app without weights, set `DETECTOR_TYPE=mock`. To reach the API from another machine, or to put it behind a reverse proxy, set `API_KEY` first, then enter the key on the dashboard's Settings page.

```bash
curl -F "file=@lab.mp4" http://localhost:8000/api/stream/upload
curl -H "Content-Type: application/json" -d '{"video_path": "lab.mp4"}' http://localhost:8000/api/stream/process
curl http://localhost:8000/api/events
```

Live feed (MJPEG): `GET /api/stream/live/feed`. Events, persons and statistics are under `/api/events`, `/api/persons` and `/api/stats`; live violation notifications arrive over the WebSocket at `/api/ws`.

## Configuration

All settings are in [`config.py`](backend/app/core/config.py).

| Group | Variables |
| --- | --- |
| Policy | `REQUIRED_PPE`, `DETECTION_CONFIDENCE_THRESHOLD`, `VIOLATION_CONFIDENCE_THRESHOLD` |
| Temporal | `TEMPORAL_FUSION_STRATEGY`, `TEMPORAL_EMA_ALPHA`, `TEMPORAL_CONFIDENCE_THRESHOLD`, `TEMPORAL_BUFFER_SIZE`, `TEMPORAL_VIOLATION_MIN_FRAMES[_CLEAR]`, `TRACK_IDLE_FRAMES`, `TRACK_MIN_HITS` |
| Identity | `ENABLE_FACE_RECOGNITION`, `FACE_RECOGNITION_THRESHOLD`, `FACE_RECOGNITION_INTERVAL`, `FACE_MIN_SAMPLES` |
| Streaming | `LIVE_STREAM_DISPLAY_FPS`, `LIVE_STREAM_PROCESS_FPS`, `LIVE_STREAM_QUEUE_SIZE`, `FRAME_SAMPLE_RATE` |
| Models | `DETECTOR_TYPE`, `USE_SAM3`, `USE_SAM2`, `MULTI_SCALE_ENABLED`, `MULTI_SCALE_FACTORS` |
| Storage and access | `DATABASE_URL`, `ENABLE_SNAPSHOT_CAPTURE`, `SNAPSHOTS_DIR`, `MAX_UPLOAD_MB`, `MAX_RETAINED_JOBS`, `API_KEY` |

## Limitations

- **No measured accuracy yet.** There is no annotated lab dataset in this repository, so no mAP, precision or recall is claimed for real video. The scorer for it is ready.
- **The PPE weights are not included.** SAM3 is gated. The automated tests therefore run neither real model.
- **Identity needs a visible face.** Until about three clear views of a face are collected, or when a mask or the camera angle hides it, a person has a temporary ID that lasts one track. Matching can miss, which creates a second record for the same person, and it was not measured on masked faces.
- **Single process.** Job status is kept in memory, and there is one camera per server.
- **It assists a safety officer and does not replace one.** No reported violation does not mean the lab is safe.

## Layout

```
backend/app/api/        routes: events, persons, stats, stream, websocket
backend/app/ml/         detectors, segmenters, tracker, identity, face gallery, association, temporal filter, pipeline, live feed
backend/app/services/   persistence, deduplication
backend/app/core/       config, database, access control
backend/eval/           event scorer, filter comparison, benchmark, results
backend/tests/          pytest suite
frontend/src/           Next.js dashboard
```
