# SentinelVision

PPE compliance monitoring for labs. It watches a camera or a recording, tracks each person, and reports **events** instead of frames: who was missing what, from when to when, with a snapshot as evidence.

Object detectors flicker. Alerting on every frame gives dozens of alerts for one missing mask. SentinelVision puts a tracker, exclusive PPE-to-person association and a temporal state machine between the detector and the alert.

FastAPI · async SQLAlchemy · YOLOv8 · YOLOv11 · SAM3 · Next.js 16 · WebSockets · MJPEG

![SentinelVision demo](.github/assets/demo.gif)

[Live dashboard demo](https://lab-safety-monitor.vercel.app/) with sample data and a prerecorded clip. No model runs there.

## How it works

```
frame ─► people (YOLOv8) ─► track (Kalman + Hungarian) ─┐
      ─► PPE and violations (YOLOv11) ─► masks (SAM3) ──┴─► one owner per detection
      ─► EMA + hysteresis per track ─► event deduplication ─► database ─► WebSocket + dashboard
```

| Stage | What it does |
| --- | --- |
| Tracking | Constant-velocity Kalman filter and Hungarian assignment on IoU, written in NumPy/SciPy. A track must be seen 3 times before it can raise a violation, and prediction carries it through short occlusions. |
| Detection | YOLOv8m finds people. A 12-class YOLOv11 model finds goggles, masks, lab coats, gloves, head masks, their `no_*` counterparts, drinking and eating. Classes are read by name from the checkpoint. |
| Association | Each detection goes to exactly one person, by overlap with that person's SAM3 mask, or with the box when segmentation is off. If "mask" and "no mask" are both detected, the stronger one is kept. |
| Temporal filter | Confidence is fused over a sliding window. A violation opens only with evidence in several frames and closes only after several clean ones. |
| Events | One record per ongoing violation: start and end in video seconds, missing items, actions, snapshot. |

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

**Speed.** On a 4-core Xeon at 2.8 GHz without a GPU, 474x900 video, 80 frames: person detection takes 449 ms per frame, and tracking, association, filtering and drawing together take 1.3 ms. PPE detection and SAM3 were not measured, so there is no end-to-end FPS figure here. `eval.benchmark` produces one on a machine with the weights.

Raw reports and scripts are in [backend/eval](backend/eval/README.md).

## Engineering notes

- **Per-source state.** Models are shared behind a lock. Tracks, temporal state and frame counts belong to one source, so a live feed and a video job run together without mixing people or events.
- **One camera, many viewers.** Viewers share one capture thread and one inference worker. Every viewer gets fresh frames with the latest detections drawn on top, while a small queue drops old frames rather than adding delay. When the last viewer leaves, the camera is released and open events are closed.
- **Fails closed.** If a model cannot load or run, `/health` says why, jobs end as `failed` and the live feed returns 503. Nothing is replaced by a guess. The mock detector is watermarked and never writes to the database.
- **Access control.** With `API_KEY` set, every `/api` route and the WebSocket require it. Without it, only requests from the same machine are accepted, and unknown browser origins are rejected.
- **Safe uploads.** Files are streamed to disk with a size cap, confined to one folder, and never overwrite each other.

## Tests

142 backend tests run in CI without a GPU or model weights. They include end-to-end runs of the real app (upload, process, track, filter, store, query, WebSocket alert, snapshot) with scripted detector output, a test that calls every API route without a key, and a contract test that runs the SAM3 code against the real Transformers classes with a tiny untrained model. CI also runs `ruff`, `eslint`, `tsc`, a production build and `pnpm audit`.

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
| SAM3 | Accept the licence for [facebook/sam3](https://huggingface.co/facebook/sam3) and set `HF_TOKEN`, or set `USE_SAM3=false` to associate by box |

To try the app without weights, set `DETECTOR_TYPE=mock`. To reach the API from another machine, or to put it behind a reverse proxy, set `API_KEY` first, then enter the key on the dashboard's Settings page.

```bash
curl -F "file=@lab.mp4" http://localhost:8000/api/stream/upload
curl -H "Content-Type: application/json" -d '{"video_path": "lab.mp4"}' http://localhost:8000/api/stream/process
curl http://localhost:8000/api/events
```

All settings are in [`config.py`](backend/app/core/config.py). The ones that matter most: `REQUIRED_PPE`, `TEMPORAL_*`, `FRAME_SAMPLE_RATE`, `LIVE_STREAM_PROCESS_FPS`, `USE_SAM3` and `MULTI_SCALE_ENABLED`.

## Limitations

- **No measured accuracy yet.** There is no annotated lab dataset in this repository, so no mAP, precision or recall is claimed for real video. The scorer for it is ready.
- **The PPE weights are not included.** SAM3 is gated. The automated tests therefore run neither real model.
- **Person IDs last for one run.** Tracking uses motion only. Someone who leaves for longer than `TRACK_IDLE_FRAMES` comes back with a new ID, and there is no face recognition.
- **Single process.** Job status is kept in memory, and there is one camera per server.
- **It assists a safety officer and does not replace one.** No reported violation does not mean the lab is safe.

## Layout

```
backend/app/api/        routes: events, persons, stats, stream, websocket
backend/app/ml/         detectors, segmenters, tracker, association, temporal filter, pipeline, live feed
backend/app/services/   persistence, deduplication
backend/app/core/       config, database, access control
backend/eval/           event scorer, filter comparison, benchmark, results
backend/tests/          pytest suite
frontend/src/           Next.js dashboard
```
