import numpy as np
import pytest

from gesture.data.recording import Recording, VideoInfo, save_recording, save_video_index
from gesture.evaluation import (
    Detection,
    EvalSettings,
    ScoredStream,
    evaluate,
    match,
    run_detector,
    trigger,
)

TUP, TDN = "TUP", "TDN"


def distances_from(matches, num_gestures=2):
    """Distance 0 where ``matches[i] == k``, else 1; -1 entries mean nothing matches."""
    d = np.ones((len(matches), num_gestures))
    for i, k in enumerate(matches):
        if k >= 0:
            d[i, k] = 0.0
    return d


# --- trigger ------------------------------------------------------------------------------------


def test_trigger_fires_once_per_run_after_persistence():
    ends = np.arange(2, 22, 2)  # 10 steps
    d = distances_from([0, 0, 0, 0, 0, -1, 0, 0, 0, -1])
    dets = trigger(ends, d, np.array([0.5, 0.5]), persistence=3)
    assert dets == [Detection(0, ends[2] - 1), Detection(0, ends[8] - 1)]  # re-armed by the break at step 5


def test_trigger_needs_full_persistence():
    d = distances_from([0, 0, -1, 0, 0, -1])
    assert trigger(np.arange(2, 14, 2), d, np.array([0.5, 0.5]), persistence=3) == []


def test_trigger_only_closest_gesture_matches():
    d = np.array([[0.2, 0.1]] * 4)  # gesture 0 is under its threshold but gesture 1 is closer
    dets = trigger(np.arange(2, 10, 2), d, np.array([0.5, 0.5]), persistence=3)
    assert [x.gesture for x in dets] == [1]


def test_trigger_switching_gesture_resets_run():
    d = distances_from([0, 0, 1, 0, 0])
    assert trigger(np.arange(2, 12, 2), d, np.array([0.5, 0.5]), persistence=3) == []


def test_trigger_per_gesture_thresholds():
    d = np.array([[0.3, 0.9]] * 3)
    ends = np.arange(2, 8, 2)
    assert trigger(ends, d, np.array([0.2, 1.0]), persistence=3) == []
    assert len(trigger(ends, d, np.array([0.4, 1.0]), persistence=3)) == 1


# --- match --------------------------------------------------------------------------------------


def test_match_grace_window_boundaries():
    instances = np.array([[0, 100, 130]])
    grace = 15
    assert match([Detection(0, 99)], instances, grace)[:3] == (0, 1, 1)  # before start
    assert match([Detection(0, 100)], instances, grace)[:3] == (1, 0, 0)  # at start
    assert match([Detection(0, 144)], instances, grace)[:3] == (1, 0, 0)  # last allowed frame
    assert match([Detection(0, 145)], instances, grace)[:3] == (0, 1, 1)  # too late


def test_match_duplicates_wrong_gesture_and_timing():
    instances = np.array([[0, 100, 130], [1, 200, 230]])
    dets = [Detection(0, 123), Detection(0, 140), Detection(0, 210)]
    tp, fp, misses, timing = match(dets, instances, grace=15)
    assert (tp, fp, misses) == (1, 2, 1)  # duplicate and wrong gesture are false positives
    assert timing == [123 - 129]


def test_match_earliest_unclaimed_instance():
    instances = np.array([[0, 100, 130], [0, 135, 160]])  # second instance starts inside the first's grace
    tp, fp, misses, _ = match([Detection(0, 120), Detection(0, 140)], instances, grace=15)
    assert (tp, fp, misses) == (2, 0, 0)


# --- evaluate -----------------------------------------------------------------------------------


def test_evaluate_pools_streams_and_accepts_per_gesture_tau():
    ends = np.arange(2, 62, 2)  # 30 steps
    matches = [-1] * 30
    matches[10:14] = [0] * 4  # gesture 0 matched around frames 21-27
    stream = ScoredStream("v", "d", ("TUP", "TDN"), ends, distances_from(matches),
                          np.array([[0, 15, 30], [1, 40, 50]]), np.ones(30), num_frames=60)
    result = evaluate([stream, stream], 0.5)
    assert (result.true_positives, result.false_positives, result.misses) == (2, 0, 2)
    assert result.minutes == pytest.approx(2 * 60 / 30 / 60)
    assert evaluate([stream], {"TUP": 0.0, "TDN": 0.5}).true_positives == 0


def test_evaluate_per_gesture_adds_up():
    ends = np.arange(2, 62, 2)
    matches = [-1] * 30
    matches[10:14] = [0] * 4  # TUP fires inside its instance
    matches[20:24] = [0] * 4  # TUP fires again during TDN: false positive
    stream = ScoredStream("v", "d", ("TUP", "TDN"), ends, distances_from(matches),
                          np.array([[0, 15, 30], [1, 40, 50]]), np.ones(30), num_frames=60)
    total, tup, tdn = evaluate([stream], 0.5), evaluate([stream], 0.5, "TUP"), evaluate([stream], 0.5, "TDN")
    assert (tup.true_positives, tup.false_positives, tup.misses) == (1, 1, 0)
    assert (tdn.true_positives, tdn.false_positives, tdn.misses) == (0, 0, 1)
    for field in ("true_positives", "false_positives", "misses"):
        assert getattr(tup, field) + getattr(tdn, field) == getattr(total, field)


# --- run_detector -----------------------------------------------------------------------------


class RecordingDetector:
    """Fake detector that remembers what it was given."""

    def __init__(self):
        self.registered = []

    def register(self, demos):
        self.registered.append({code: (rec.video, s, e) for code, (rec, s, e) in demos.items()})

    def score(self, rec, ends):
        return np.ones((len(ends), len(self.registered[-1])))


def write_subject(tmp_path, subject="S1_1", save_index=True):
    """One subject with 4 videos; video c has no TDN; in video b the hand is lost during TUP."""
    videos = []
    for name, segs in {
        "a": [("NOG", 0, 10), (TUP, 10, 20), ("NOG", 20, 30), (TDN, 30, 40)],
        "b": [(TDN, 0, 10), (TUP, 10, 20), ("NOG", 20, 40)],
        "c": [("NOG", 0, 15), (TUP, 15, 25), ("NOG", 25, 40)],
        "d": [(TUP, 0, 10), (TDN, 10, 20), ("NOG", 20, 40)],
    }.items():
        video = f"{subject}_R_#{name}"
        present = np.ones(40, bool)
        if name == "b":
            present[10:20] = False
        landmarks = np.where(present[:, None, None], 0.5, np.nan).astype(np.float32) * np.ones((40, 21, 3), np.float32)
        rec = Recording(video, subject, landmarks, present, np.array([(a, b) for _, a, b in segs], np.int32),
                        np.array([code for code, _, _ in segs]), (640, 480))
        save_recording(rec, "raw", tmp_path)
        videos.append(VideoInfo(video, subject, "test", 40))
    if save_index:
        save_video_index(videos, tmp_path)
    return videos


def test_run_detector_rotations(tmp_path):
    write_subject(tmp_path)
    det = RecordingDetector()
    streams = run_detector(det, ["S1_1"], EvalSettings(gestures=("TUP", "TDN")), data_dir=tmp_path)
    assert len(streams) == 12  # 4 demo videos x 3 streams
    assert det.registered[0] == {"TUP": ("S1_1_R_#a", 10, 20), "TDN": ("S1_1_R_#a", 30, 40)}
    assert {s.video for s in streams if s.demo_video == "S1_1_R_#a"} == {"S1_1_R_#b", "S1_1_R_#c", "S1_1_R_#d"}

    # Demo video c has no TDN: only TUP is registered, and TDN instances in the streams are dropped.
    from_c = [s for s in streams if s.demo_video == "S1_1_R_#c"]
    assert all(s.gestures == ("TUP",) for s in from_c)
    stream_d = next(s for s in from_c if s.video == "S1_1_R_#d")
    np.testing.assert_array_equal(stream_d.instances, [[0, 0, 10]])
    np.testing.assert_array_equal(stream_d.ends, np.arange(2, 41, 2))

    # Demo video b lost the hand during TUP: the demo is rejected (not passed to the detector),
    # but TUP keeps an all-inf column so its stream instances still count (as misses).
    assert det.registered[1] == {"TDN": ("S1_1_R_#b", 0, 10)}
    from_b = [s for s in streams if s.demo_video == "S1_1_R_#b"]
    assert all(s.gestures == ("TUP", "TDN") and np.isinf(s.distances[:, 0]).all() for s in from_b)
    assert all((s.instances[:, 0] == 0).sum() == 1 for s in from_b)  # each stream's TUP instance is kept

    # Recent presence: stream b has no hand in frames 10-19.
    stream_b = next(s for s in streams if s.video == "S1_1_R_#b")
    np.testing.assert_allclose(stream_b.recent_presence[stream_b.ends == 20], [10 / 30])  # frames -10..19: 10 of 30


def test_evaluate_no_hand_no_detection():
    ends = np.arange(2, 62, 2)
    matches = [-1] * 30
    matches[10:14] = [0] * 4
    instances = np.array([[0, 15, 30]])
    with_hand = ScoredStream("v", "d", ("TUP",), ends, distances_from(matches, 1), instances, np.ones(30), 60)
    no_hand = ScoredStream("v", "d", ("TUP",), ends, distances_from(matches, 1), instances, np.full(30, 0.4), 60)
    assert evaluate([with_hand], 0.5).true_positives == 1
    assert evaluate([no_hand], 0.5).true_positives == 0


def test_evaluate_rejects_mixed_settings():
    ends = np.arange(2, 12, 2)
    a = ScoredStream("v", "d", ("TUP",), ends, np.ones((5, 1)), np.zeros((0, 3), int), np.ones(5), 10)
    b = ScoredStream("v", "d", ("TUP",), ends, np.ones((5, 1)), np.zeros((0, 3), int), np.ones(5), 10,
                     EvalSettings(grace_s=1.0))
    with pytest.raises(ValueError, match="different EvalSettings"):
        evaluate([a, b], 0.5)


def test_run_detector_cross_person_keeps_streams(tmp_path):
    videos = write_subject(tmp_path, "S1_1", save_index=False) + write_subject(tmp_path, "S2_1", save_index=False)
    save_video_index(videos, tmp_path)
    settings = EvalSettings(gestures=("TUP", "TDN"))
    same = run_detector(RecordingDetector(), ["S1_1"], settings, data_dir=tmp_path)
    det = RecordingDetector()
    cross = run_detector(det, ["S1_1"], settings, data_dir=tmp_path, demo_subjects={"S1_1": "S2_1"})
    assert [s.video for s in cross] == [s.video for s in same]  # identical streams, same order
    assert [s.demo_video for s in cross] == [s.demo_video.replace("S1_1", "S2_1") for s in same]
    assert det.registered[0] == {"TUP": ("S2_1_R_#a", 10, 20), "TDN": ("S2_1_R_#a", 30, 40)}
