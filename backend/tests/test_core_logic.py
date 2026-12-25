import pytest

from app.core.paths import resolve_video, safe_video_name
from app.ml.temporal_filter import TemporalFilter
from app.services.deduplication import DeduplicationManager


def feed(flt, person, frames):
    out = None
    for missing in frames:
        flt.begin_frame()
        out = flt.update(person, missing)
    return out


class TestTemporalFilterBinary:
    def test_needs_min_frames_before_violation(self):
        flt = TemporalFilter(min_frames_for_violation=2)
        flt.begin_frame()
        assert not flt.update("p", ["mask"])["is_violation"]
        flt.begin_frame()
        assert flt.update("p", ["mask"])["is_violation"]

    def test_flicker_does_not_trigger(self):
        flt = TemporalFilter()
        out = feed(flt, "p", [["mask"], [], ["mask"], [], ["mask"]])
        assert not out["is_violation"]

    def test_hysteresis_holds_then_clears(self):
        flt = TemporalFilter(min_frames_for_clear=3)
        feed(flt, "p", [["mask"], ["mask"]])
        assert feed(flt, "p", [[]])["is_violation"]
        assert feed(flt, "p", [[]])["is_violation"]
        assert not feed(flt, "p", [[]])["is_violation"]
        assert "p" not in flt.active_violations

    def test_stable_set_is_window_intersection(self):
        flt = TemporalFilter(buffer_size=3)
        out = feed(flt, "p", [["mask", "coat"], ["mask"], ["mask", "goggles"]])
        assert out["stable_missing_ppe"] == ["mask"]

    def test_tracks_are_independent(self):
        flt = TemporalFilter()
        feed(flt, "a", [["mask"], ["mask"]])
        assert not feed(flt, "b", [[], []])["is_violation"]


class TestTemporalFilterConfidence:
    def step(self, flt, conf):
        flt.begin_frame()
        return flt.update_with_confidence("p", conf)

    def test_ema_weights_recent_frames(self):
        flt = TemporalFilter(fusion_strategy="ema", ema_alpha=0.7, confidence_threshold=0.4)
        self.step(flt, {"no_mask": 0.5})
        out = self.step(flt, {"no_mask": 1.0})
        assert out["fused_confidence"]["no_mask"] == pytest.approx(0.7 * 1.0 + 0.3 * 0.5)
        assert out["stable_missing_ppe"] == ["mask"]

    def test_single_false_positive_never_opens_a_violation(self):
        flt = TemporalFilter()
        states = [self.step(flt, {"no_mask": 0.99} if i == 5 else {})["is_violation"] for i in range(12)]
        assert not any(states)

    def test_empty_frame_inside_a_violation_is_held(self):
        flt = TemporalFilter()
        states = [self.step(flt, {} if i == 5 else {"no_mask": 0.8})["is_violation"] for i in range(12)]
        assert states == [False] + [True] * 11

    def test_violation_clears_after_configured_clean_frames(self):
        flt = TemporalFilter(min_frames_for_clear=3)
        for _ in range(3):
            self.step(flt, {"no_mask": 0.8})
        assert [self.step(flt, {})["is_violation"] for _ in range(3)] == [True, True, False]

    def test_actions_are_filtered_like_ppe(self):
        flt = TemporalFilter()
        flicker = [flt.update_with_confidence("a", {}, {"drinking": 0.31} if i % 2 else {}) for i in range(10)]
        assert not any(out["is_violation"] for out in flicker)
        out = [flt.update_with_confidence("b", {}, {"drinking": 0.8}) for _ in range(2)][-1]
        assert out["stable_actions"] == ["drinking"] and out["stable_missing_ppe"] == []

    def test_threshold_gates_violation(self):
        flt = TemporalFilter(fusion_strategy="mean", confidence_threshold=0.6)
        self.step(flt, {"no_mask": 0.5})
        assert not self.step(flt, {"no_mask": 0.5})["is_violation"]

    def test_max_strategy(self):
        flt = TemporalFilter(fusion_strategy="max", confidence_threshold=0.9)
        self.step(flt, {"no_mask": 0.95})
        assert self.step(flt, {"no_mask": 0.1})["is_violation"]

    def test_non_no_keys_never_violate(self):
        flt = TemporalFilter(confidence_threshold=0.1)
        self.step(flt, {"mask": 0.99})
        assert not self.step(flt, {"mask": 0.99})["is_violation"]


class TestTemporalFilterLifecycle:
    def test_prune_idle_drops_vanished_tracks_only(self):
        flt = TemporalFilter()
        for _ in range(3):
            flt.begin_frame()
            flt.update("gone", ["mask"])
            flt.update("here", ["mask"])
        for _ in range(10):
            flt.begin_frame()
            flt.update("here", ["mask"])
        assert flt.prune_idle(5) == ["gone"]
        assert "gone" not in flt.active_violations and "here" in flt.active_violations
        assert "gone" not in flt.violation_history and "gone" not in flt.clear_counter

    def test_clear_all_resets(self):
        flt = TemporalFilter()
        feed(flt, "p", [["mask"], ["mask"]])
        flt.clear_all()
        assert not flt.active_violations and not flt._last_seen


def start(mgr, person="p", ppe=("mask",), frame=1, src="v"):
    mgr.register_event("e1", person, src, list(ppe), frame, __import__("datetime").datetime.now())


class TestDeduplication:
    def test_new_then_continuing_then_ended(self):
        mgr = DeduplicationManager()
        assert mgr.should_create_event("p", "v", ["mask"], 1)[:3] == (True, None, "new")
        start(mgr)
        assert mgr.should_create_event("p", "v", ["mask"], 2)[2] == "continuing"
        create, ended, reason, final = mgr.should_create_event("p", "v", [], 3)
        assert (create, ended, reason) == (False, "e1", "ended")
        assert final == {"ppe": ["mask"], "actions": []}

    def test_subset_is_same_event_and_union_accumulates(self):
        mgr = DeduplicationManager()
        start(mgr, ppe=("mask", "coat"))
        assert mgr.should_create_event("p", "v", ["mask"], 2)[2] == "continuing"
        assert mgr.should_create_event("p", "v", ["mask", "goggles"], 3)[2] == "continuing"
        [(_, _, final)] = mgr.finalize_video("v")
        assert set(final["ppe"]) == {"mask", "coat", "goggles"}

    def test_disjoint_ppe_starts_new_event(self):
        mgr = DeduplicationManager()
        start(mgr, ppe=("mask",))
        create, ended, reason, _ = mgr.should_create_event("p", "v", ["goggles"], 2)
        assert (create, ended, reason) == (True, "e1", "changed")

    def test_sources_do_not_interfere(self):
        mgr = DeduplicationManager()
        start(mgr, src="a")
        assert mgr.should_create_event("p", "b", ["mask"], 1)[2] == "new"

    def test_action_violation_alone_creates_event(self):
        assert DeduplicationManager().should_create_event("p", "v", ["action:eating"], 1)[0]

    def test_finalize_video_closes_only_that_video(self):
        mgr = DeduplicationManager()
        start(mgr, src="a")
        mgr.register_event("e2", "q", "b", ["mask"], 1, __import__("datetime").datetime.now())
        assert [e[0] for e in mgr.finalize_video("a")] == ["e1"]
        assert mgr.get_active_violation("q", "b")


class TestExpireUnseen:
    def test_closes_event_of_vanished_track_at_last_seen_frame(self):
        mgr = DeduplicationManager()
        start(mgr, frame=1)
        mgr.should_create_event("p", "v", ["mask"], 5)
        assert mgr.expire_unseen("v", set(), 20, max_idle_frames=30) == []
        expired = mgr.expire_unseen("v", set(), 40, max_idle_frames=30)
        assert expired == [("e1", 5, {"ppe": ["mask"], "actions": []})]
        assert mgr.get_active_violation("p", "v") is None

    def test_visible_tracks_are_never_expired(self):
        mgr = DeduplicationManager()
        start(mgr, frame=1)
        assert mgr.expire_unseen("v", {"p"}, 500, max_idle_frames=1) == []

    def test_other_videos_untouched(self):
        mgr = DeduplicationManager()
        start(mgr, src="a")
        assert mgr.expire_unseen("b", set(), 500, max_idle_frames=1) == []


class TestVideoPaths:
    @pytest.mark.parametrize("name", ["a.mp4", "A.MOV", "clip.webm"])
    def test_accepts_video_names(self, name):
        assert safe_video_name(name) == name

    @pytest.mark.parametrize(
        "name,expected",
        [("../../etc/x.mp4", "x.mp4"), ("..\\..\\win\\y.avi", "y.avi"), ("/abs/z.mkv", "z.mkv")],
    )
    def test_strips_directories(self, name, expected):
        assert safe_video_name(name) == expected

    @pytest.mark.parametrize("name", ["", None, "..", "notes.txt", "x.mp4.exe", "dir/"])
    def test_rejects_invalid(self, name):
        with pytest.raises(ValueError):
            safe_video_name(name)

    def test_resolve_stays_inside_directory(self, tmp_path):
        (tmp_path / "ok.mp4").write_bytes(b"x")
        outside = tmp_path.parent / "secret.mp4"
        outside.write_bytes(b"x")
        assert resolve_video(tmp_path, "ok.mp4").name == "ok.mp4"
        assert resolve_video(tmp_path, str(tmp_path / "ok.mp4")).name == "ok.mp4"
        with pytest.raises(FileNotFoundError):
            resolve_video(tmp_path, "../secret.mp4")
        with pytest.raises(FileNotFoundError):
            resolve_video(tmp_path, "missing.mp4")
