import numpy as np
import pytest

from app.ml.tracker import KalmanBox, PersonTracker, iou_matrix


def box(cx, cy=200, w=80, h=200):
    return {"box": [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]}


def ids(tracker, *centres):
    return [d["track_id"] for d in tracker.update([box(c) for c in centres])]


def test_stationary_and_moving_people_keep_their_ids():
    tracker = PersonTracker()
    assert ids(tracker, 100, 400) == [1, 2]
    for step in range(1, 30):
        assert ids(tracker, 100, 400 - 5 * step) == [1, 2]


def test_ids_follow_people_and_not_detection_order():
    tracker = PersonTracker()
    ids(tracker, 100, 400)
    assert ids(tracker, 400, 100) == [2, 1]


def test_track_state_needs_min_hits():
    tracker = PersonTracker(min_hits=3)
    assert [tracker.update([box(100)])[0]["track_state"] for _ in range(4)] == ["tentative"] * 2 + ["confirmed"] * 2


def test_prediction_bridges_an_occlusion_of_a_moving_person():
    """After the gap the person is 160 px on, two box widths from the last box seen."""
    tracker = PersonTracker()
    for step in range(15):
        ids(tracker, 100 + 20 * step)
    last_seen = 100 + 20 * 14
    for _ in range(7):
        tracker.update([])
    returned = last_seen + 20 * 8
    assert iou_matrix(np.array([box(last_seen)["box"]]), np.array([box(returned)["box"]]))[0, 0] == 0
    assert ids(tracker, returned) == [1]


def test_confirmed_track_expires_and_the_person_returns_as_a_new_track():
    tracker = PersonTracker(max_age=5)
    for _ in range(3):
        ids(tracker, 100)
    for _ in range(6):
        tracker.update([])
    assert tracker.tracks == [] and ids(tracker, 100) == [2]


def test_one_frame_ghost_is_dropped():
    tracker = PersonTracker()
    ids(tracker, 100)
    tracker.update([])
    assert tracker.tracks == []


def test_confirmed_track_wins_over_a_tentative_one():
    tracker = PersonTracker()
    for _ in range(3):
        ids(tracker, 100)
    ids(tracker, 100, 130)  # a second, tentative box right next to the first
    assert ids(tracker, 103) == [1]


def test_assignment_is_globally_optimal():
    """Greedy matching would give the first track the second detection and lose a person."""
    tracker = PersonTracker(iou_threshold=0.1)
    ids(tracker, 100, 150)
    assert ids(tracker, 125, 175) == [1, 2]


def test_kalman_learns_velocity():
    kalman = KalmanBox(box(0)["box"])
    for step in range(1, 40):
        kalman.predict()
        kalman.update(box(10 * step)["box"])
    assert kalman.mean[4] == pytest.approx(10, abs=0.5)
