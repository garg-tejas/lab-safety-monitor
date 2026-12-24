"""Raw vs EMA vs EMA + hysteresis on simulated detector noise.

The noise is synthetic: no video and no model is involved, so the scores show how the
filter behaves under stated error rates, not how accurate the system is in a lab. The
filter, event deduplication and scorer are the real ones.

Each clip has one tracked person who is or is not missing a mask. The simulated detector
misses a real violation (`miss`) or reports a false one (`false_alarm`) with a given
probability. Errors are either independent per frame or arrive in bursts, because real
detectors tend to repeat a mistake on consecutive frames.

    python -m eval.filter_comparison --output eval/results/filter_comparison.json
"""

import argparse
import json
import random
import statistics
from datetime import datetime
from pathlib import Path

from app.core.config import Settings
from app.ml.temporal_filter import TemporalFilter
from app.services.deduplication import DeduplicationManager

from .event_metrics import score_events

FPS = 10
CLIP_SECONDS = 60
CLIPS = 40  # half contain two violations of 4-12 s, half contain none
SEEDS = range(10)
LABEL = "face mask"
BURST_FRAMES = 4  # mean length of an error burst

SCENARIOS = {
    "light noise": {"miss": 0.05, "false_alarm": 0.01, "burst": 1},
    "moderate noise": {"miss": 0.15, "false_alarm": 0.03, "burst": 1},
    "heavy noise": {"miss": 0.30, "false_alarm": 0.05, "burst": 1},
    "moderate noise in bursts": {"miss": 0.15, "false_alarm": 0.03, "burst": BURST_FRAMES},
}


def variants(settings):
    """All use the configured confidence threshold; only the memory differs."""
    ema = {
        "buffer_size": settings.TEMPORAL_BUFFER_SIZE,
        "fusion_strategy": "ema",
        "ema_alpha": settings.TEMPORAL_EMA_ALPHA,
    }
    hysteresis = {
        "min_frames_for_violation": settings.TEMPORAL_VIOLATION_MIN_FRAMES,
        "min_frames_for_clear": settings.TEMPORAL_VIOLATION_MIN_FRAMES_CLEAR,
    }
    off = {"min_frames_for_violation": 1, "min_frames_for_clear": 1}
    options = {
        "raw": {"buffer_size": 1, **off},
        "ema": {**ema, **off},
        "ema + hysteresis (default)": {**ema, **hysteresis},
        # Not the default: about one second of memory at 10 fps instead of 0.3 s.
        "ema + 1 s hysteresis": {**ema, "buffer_size": 10, "min_frames_for_violation": 5, "min_frames_for_clear": 10},
    }
    return {k: {**v, "confidence_threshold": settings.TEMPORAL_CONFIDENCE_THRESHOLD} for k, v in options.items()}


def ground_truth(rng, positive):
    """Two non-overlapping violations, one in each half of the clip, as (start, end) frames."""
    if not positive:
        return []
    half = CLIP_SECONDS * FPS // 2
    spans = []
    for offset in (0, half):
        length = rng.randint(4 * FPS, 12 * FPS)
        start = offset + rng.randint(FPS, half - length - FPS)
        spans.append((start, start + length))
    return spans


def error_frames(rng, frames, rate, burst):
    """Frames with an error: `rate` overall, in runs of mean length `burst` (1 = independent)."""
    if burst == 1:
        return [rng.random() < rate for _ in range(frames)]
    stop = 1 / burst
    start = rate * stop / (1 - rate)
    errors, active = [], rng.random() < rate
    for _ in range(frames):
        errors.append(active)
        active = rng.random() >= stop if active else rng.random() < start
    return errors


def simulate(rng, spans, scenario):
    """Confidence of `no_face mask` per frame, 0.0 where the detector reports nothing."""
    frames = CLIP_SECONDS * FPS
    misses = error_frames(rng, frames, scenario["miss"], scenario["burst"])
    alarms = error_frames(rng, frames, scenario["false_alarm"], scenario["burst"])
    truth = [any(start <= f < end for start, end in spans) for f in range(frames)]
    return [
        rng.uniform(0.45, 0.95) if (not misses[f] if truth[f] else alarms[f]) else 0.0 for f in range(frames)
    ]


def detect_events(confidences, options, clip):
    """Run the filter and the deduplication exactly as the pipeline does, one track."""
    temporal, dedup, events, open_event = TemporalFilter(**options), DeduplicationManager(), [], None

    def close(end_frame):
        events.append({"id": f"{clip}-{len(events)}", "clip": clip, "subject": "p", "label": LABEL,
                       "start": open_event / FPS, "end": (end_frame + 1) / FPS})

    for frame, confidence in enumerate(confidences):
        temporal.begin_frame()
        result = temporal.update_with_confidence("p", {f"no_{LABEL}": confidence} if confidence else {})
        create, ended, _, _ = dedup.should_create_event("p", clip, result["stable_missing_ppe"], frame)
        if ended:
            close(frame - 1)
        if create:
            dedup.register_event(f"{clip}-{frame}", "p", clip, result["stable_missing_ppe"], frame, datetime.now())
            open_event = frame
    for _, last_frame, _ in dedup.finalize_video(clip):
        close(last_frame)
    return events


def evaluate(seed, scenario, options):
    rng = random.Random(seed)
    reference, predictions = [], []
    durations = {f"clip-{i}": float(CLIP_SECONDS) for i in range(CLIPS)}
    for index, clip in enumerate(durations):
        spans = ground_truth(rng, index % 2 == 0)
        reference += [
            {"id": f"{clip}-t{i}", "clip": clip, "subject": "p", "label": LABEL, "start": s / FPS, "end": e / FPS}
            for i, (s, e) in enumerate(spans)
        ]
        predictions += detect_events(simulate(rng, spans, scenario), options, clip)
    return score_events(reference, predictions, durations, threshold=0.5)


METRICS = {
    "precision": "precision",
    "recall": "recall",
    "events_per_real_event": None,
    "false_alerts_per_minute": "false_alerts_per_minute",
    "onset_delay_seconds": "mean_signed_onset_difference_seconds",
}


def compare(settings, seeds=SEEDS):
    table = {}
    for name, scenario in SCENARIOS.items():
        table[name] = {}
        for variant, options in variants(settings).items():
            reports = [evaluate(seed, scenario, options) for seed in seeds]
            row = {}
            for metric, key in METRICS.items():
                values = [r[key] if key else r["predicted_events"] / r["reference_events"] for r in reports]
                values = [v for v in values if v is not None]
                row[metric] = None if not values else {
                    "mean": round(statistics.mean(values), 3),
                    "stdev": round(statistics.pstdev(values), 3),
                }
            table[name][variant] = row
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    settings = Settings(_env_file=None)  # defaults, not this machine's .env
    results = compare(settings)
    report = {
        "kind": "simulation: synthetic detector noise, no video and no model",
        "protocol": {
            "fps": FPS, "clip_seconds": CLIP_SECONDS, "clips": CLIPS, "seeds": len(SEEDS), "iou_threshold": 0.5,
            "scenarios": SCENARIOS, "variants": variants(settings),
        },
        "results": results,
    }
    for scenario, rows in results.items():
        print(f"\n{scenario}\n{'':28}" + "".join(f"{m:>25}" for m in METRICS))
        for variant, row in rows.items():
            print(f"{variant:28}" + "".join(f"{row[m]['mean'] if row[m] else '-':>25}" for m in METRICS))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
