import numpy as np
import pytest

from gesture.config import FPS
from gesture.data.ipn_hands import save_recording, save_video_index
from gesture.data.recording import CLASS_CODES, Recording, VideoInfo
from gesture.encoder.sampler import EpisodeSampler, training_recordings, validation_subjects
from gesture.encoder.settings import EncoderSettings
from gesture.evaluation import recent_presence

NOG, C1F, C2F = (CLASS_CODES.index(c) for c in ("NOG", "C1F", "C2F"))
SEGMENTS = [(NOG, 0, 100), (C1F, 100, 130), (NOG, 130, 200), (C2F, 200, 240), (NOG, 240, 400)]
SETTINGS = EncoderSettings(train_gestures=("C1F", "C2F"), episode_gestures=2, background_windows=6)


def recording(video, subject, present=None):
    """400 frames with the layout of ``SEGMENTS`` and a fixed, non-degenerate hand."""
    present = np.ones(400, bool) if present is None else present
    hand = np.random.default_rng(0).uniform(0.3, 0.7, (21, 3)).astype(np.float32)
    landmarks = np.where(present[:, None, None], hand, np.nan).astype(np.float32)
    return Recording(video, subject, landmarks, present, np.array(SEGMENTS, np.int32))


def recordings():
    """Subject A: two videos; in a2 the hand is lost for half of C1F and for the last 120 frames.
    Subject B: one video."""
    present = np.ones(400, bool)
    present[100:115] = False
    present[280:] = False
    return [recording("a1", "A"), recording("a2", "A", present), recording("b1", "B")]


def episodes(settings=SETTINGS, n=50, seed=0):
    recs = recordings()
    sampler = EpisodeSampler(recs, settings, np.random.default_rng(seed))
    return recs, [sampler.sample() for _ in range(n)]


def test_shapes():
    _, (ep, *_) = episodes(n=1)
    assert ep.support.shape == ep.query.shape == (2, 32, 44)
    assert ep.background.shape == (6, 32, 44) and ep.background_mask.shape == (6, 32)
    assert set(ep.gestures) == {"C1F", "C2F"}


def test_window_lengths_come_from_the_support():
    end_of = {"C1F": 130, "C2F": 240}
    for ep in episodes()[1]:
        for code, sup, qry in zip(ep.gestures, ep.support_sources, ep.query_sources):
            duration = 30 if code == "C1F" else 40
            assert sup.end == qry.end == end_of[code]  # both end at their instance's end
            assert sup.seconds == qry.seconds == pytest.approx(min(1.25 * duration / FPS, 3.0))
            assert sup.video != qry.video  # a different instance (one instance per video here)
        assert {b.seconds for b in ep.background_sources} <= {s.seconds for s in ep.support_sources}


def test_window_cap():
    settings = EncoderSettings(train_gestures=("C1F", "C2F"), episode_gestures=2, max_window_s=1.0)
    for ep in episodes(settings, n=10)[1]:
        assert all(s.seconds == 1.0 for s in ep.support_sources + ep.query_sources)


@pytest.mark.parametrize("mode", ["same", "different"])
def test_query_subject(mode):
    settings = EncoderSettings(train_gestures=("C1F", "C2F"), episode_gestures=2, query_subject=mode)
    subject = {"a1": "A", "a2": "A", "b1": "B"}
    for ep in episodes(settings)[1]:
        for sup, qry in zip(ep.support_sources, ep.query_sources):
            assert (subject[sup.video] == subject[qry.video]) == (mode == "same")


def test_query_subject_any_mixes():
    pairs = {(s.video[0], q.video[0]) for ep in episodes()[1] for s, q in zip(ep.support_sources, ep.query_sources)}
    assert ("a", "a") in pairs and ("a", "b") in pairs


def test_support_presence_bar():
    for ep in episodes()[1]:
        for code, sup in zip(ep.gestures, ep.support_sources):
            assert not (code == "C1F" and sup.video == "a2")  # a2's C1F has a hand in only 50%


def test_background_inside_non_gesture_with_hand():
    recs, eps = episodes()
    by_video = {r.video: r for r in recs}
    non_gesture = [(a, b) for k, a, b in SEGMENTS if k == NOG]
    for ep in eps:
        for src in ep.background_sources:
            start = src.end - round(src.seconds * FPS)
            assert any(a <= start and src.end <= b for a, b in non_gesture)
            assert recent_presence(by_video[src.video], np.array([src.end]), 1.0)[0] >= 0.5


def test_same_seed_same_episode():
    a, b = episodes(n=3, seed=7)[1], episodes(n=3, seed=7)[1]
    for x, y in zip(a, b):
        assert x.background_sources == y.background_sources
        np.testing.assert_array_equal(x.query, y.query)


def test_validation_subjects_are_excluded(tmp_path):
    videos = []
    for k in range(8):
        split = "test" if k >= 6 else "train"
        rec = recording(f"S{k}_1_R_#1", f"S{k}_1")
        save_recording(rec, "raw", tmp_path)
        videos.append(VideoInfo(rec.video, rec.subject, split, 400))
    save_video_index(videos, tmp_path)
    settings = EncoderSettings(num_validation_subjects=2)
    held_out = validation_subjects(settings, tmp_path)
    assert held_out == validation_subjects(settings, tmp_path) and len(held_out) == 2
    subjects = {r.subject for r in training_recordings(settings, data_dir=tmp_path)}
    assert subjects == {f"S{k}_1" for k in range(6)} - set(held_out)
