"""The simulation is reproducible and the published results match the current code."""

import json
from pathlib import Path

import pytest

from app.core.config import Settings
from eval import filter_comparison as fc

PUBLISHED = Path(fc.__file__).parent / "results" / "filter_comparison.json"


def test_noise_has_the_stated_rate_and_burst_length():
    rng = fc.random.Random(1)
    errors = fc.error_frames(rng, 200_000, 0.15, 4)
    bursts = sum(now and not before for before, now in zip([False, *errors], errors))
    assert sum(errors) / len(errors) == pytest.approx(0.15, abs=0.01)
    assert sum(errors) / bursts == pytest.approx(4, abs=0.2)


def test_a_perfect_detector_scores_perfectly():
    clean = {"miss": 0.0, "false_alarm": 0.0, "burst": 1}
    for name, options in fc.variants(Settings(_env_file=None)).items():
        report = fc.evaluate(0, clean, options)
        assert (report["precision"], report["recall"]) == (1, 1), name


def test_published_results_are_current():
    published = json.loads(PUBLISHED.read_text())
    settings = Settings(_env_file=None)
    assert published["protocol"]["variants"] == fc.variants(settings)
    rows = fc.compare(settings, seeds=range(1))["light noise"]
    for variant, row in rows.items():
        expected = published["results"]["light noise"][variant]["precision"]
        assert row["precision"]["mean"] == pytest.approx(expected["mean"], abs=4 * expected["stdev"] + 0.01)
