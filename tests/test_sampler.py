import numpy as np
import pytest

from gesture.config import FPS
from gesture.data.recording import Recording, VideoInfo, save_recording, save_video_index
from gesture.encoder.sampler import EpisodeSampler, MixedSampler, RecordingPool, dataset_subjects
from gesture.encoder.settings import EncoderSettings
from gesture.evaluation import recent_presence

NOG, C1F, C2F = "NOG", "C1F", "C2F"
SEGMENTS = [(NOG, 0, 100), (C1F, 100, 130), (NOG, 130, 200), (C2F, 200, 240), (NOG, 240, 400)]
SETTINGS = EncoderSettings(train_gestures=("C1F", "C2F"), episode_gestures=2, background_windows=6)


def recording(video, subject, present=None):
    """400 frames with the layout of ``SEGMENTS`` and a fixed, non-degenerate hand."""
    present = np.ones(400, bool) if present is None else present
    hand = np.random.default_rng(0).uniform(0.3, 0.7, (21, 3)).astype(np.float32)
    landmarks = np.where(present[:, None, None], hand, np.nan).astype(np.float32)
    return Recording(video, subject, landmarks, present, np.array([(a, b) for _, a, b in SEGMENTS], np.int32),
                     np.array([code for code, _, _ in SEGMENTS]), (640, 480))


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


def test_subjects_and_recordings_come_from_the_index_split(tmp_path):
    videos = []
    for k, split in enumerate(["train"] * 4 + ["val"] * 2 + ["test"] * 2):
        rec = recording(f"S{k}_1_R_#1", f"S{k}_1")
        save_recording(rec, "raw", tmp_path)
        videos.append(VideoInfo(rec.video, rec.subject, split, 400))
    save_video_index(videos, tmp_path)
    dirs = {"ipn": tmp_path}
    assert dataset_subjects("ipn", "val", dirs) == ("S4_1", "S5_1")
    assert dataset_subjects("ipn", data_dirs=dirs) == tuple(f"S{k}_1" for k in range(8))
    pool = RecordingPool(EncoderSettings(train_gestures=("C1F", "C2F")), data_dirs=dirs)
    assert {r.subject for r in pool.training()["ipn"]} == {f"S{k}_1" for k in range(4)}
    assert {r.subject for r in pool.background()} == {f"S{k}_1" for k in range(4)}
    assert [r.subject for r in pool.get("ipn", ("S7_1", "S6_1"))] == ["S6_1", "S7_1"]


def test_no_background_windows():
    settings = EncoderSettings(train_gestures=("C1F", "C2F"), episode_gestures=2, background_windows=0)
    _, (ep, *_) = episodes(settings, n=1)
    assert ep.background.shape == (0, 32, 44) and ep.background_mask.shape == (0, 32) and ep.background_sources == ()


def zenodo_recording(video, subject):
    """Like `recording`, but labelled with three Zenodo gestures and Zenodo idle (no background)."""
    labels = {"NOG": "Z00", "C1F": "Z05", "C2F": "Z06"}
    segments = SEGMENTS[:-1] + [("Z07", 240, 300), ("NOG", 300, 400)]
    rec = recording(video, subject)
    return Recording(video, subject, np.array(rec.landmarks), np.array(rec.present),
                     np.array([(a, b) for _, a, b in segments], np.int32),
                     np.array([labels.get(code, code) for code, _, _ in segments]), (1920, 1080))


MIXED = EncoderSettings(train_gestures=("C1F", "C2F", "Z05", "Z06", "Z07"), episode_gestures=2, background_windows=3)


def mixed_sampler(seed=0):
    ipn = recordings()
    zen = [zenodo_recording("z1", "ZA"), zenodo_recording("z2", "ZA"), zenodo_recording("z3", "ZB")]
    return MixedSampler({"ipn": ipn, "zenodo": zen}, MIXED, seed, background_recordings=ipn)


def test_mixed_sampler_never_mixes_datasets_and_picks_by_class_count():
    sampler = mixed_sampler()
    eps = [sampler.sample() for _ in range(2000)]
    from_zenodo = [all(g.startswith("Z") for g in e.gestures) for e in eps]
    assert all(z or not any(g.startswith("Z") for g in e.gestures) for z, e in zip(from_zenodo, eps))
    assert np.mean(from_zenodo) == pytest.approx(3 / 5, abs=0.04)  # 3 of the 5 training gestures
    # background always comes from the IPN pool, also in Zenodo episodes
    assert all(b.video in {"a1", "a2", "b1"} for e in eps for b in e.background_sources)


def test_mixed_sampler_with_one_dataset_equals_episode_sampler():
    recs = recordings()
    mixed = MixedSampler({"ipn": recs}, SETTINGS, 7)
    plain = EpisodeSampler(recs, SETTINGS, np.random.default_rng(7))
    for _ in range(5):
        a, b = mixed.sample(), plain.sample()
        assert (a.gestures, a.support_sources, a.query_sources, a.background_sources) == (
            b.gestures, b.support_sources, b.query_sources, b.background_sources)


def test_mixed_sampler_rejects_too_few_gestures_per_dataset():
    with pytest.raises(ValueError, match="fewer than"):
        MixedSampler({"ipn": recordings()}, EncoderSettings(train_gestures=("C1F", "C2F"), episode_gestures=3), 0)
