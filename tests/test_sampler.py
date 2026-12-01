import dataclasses

import numpy as np
import pytest

from gesture.config import FPS
from gesture.data.recording import Recording, VideoInfo, save_recording, save_video_index
from gesture.encoder.sampler import EpisodeSampler, MixedSampler, RecordingPool, augment, dataset_subjects
from gesture.encoder.settings import AUGMENTATIONS, EncoderSettings, augmentation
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


def hand_windows(seed=0):
    """Two random windows; window 0 has no hand in its first 4 frames."""
    mask = np.ones((2, 32), bool)
    mask[0, :4] = False
    feats = np.random.default_rng(seed).normal(size=(2, 32, 44)).astype(np.float32) * mask[..., None]
    return feats, mask


def test_augmentation_off_changes_nothing_and_draws_nothing():
    feats, mask = hand_windows()
    out, rng = feats.copy(), np.random.default_rng(0)
    augment(out, mask, EncoderSettings(), rng)
    np.testing.assert_array_equal(out, feats)
    assert rng.random() == np.random.default_rng(0).random()


def test_augment_rotation_turns_shape_and_movement_together():
    feats, mask = hand_windows()
    out = feats.copy()
    augment(out, mask, EncoderSettings(**augmentation("rotation")), np.random.default_rng(1))
    xy = lambda f: f[..., :42].reshape(*f.shape[:2], 21, 2)  # 20 shape pairs + movement
    turn = np.angle(np.exp(1j * (np.arctan2(xy(out)[..., 1], xy(out)[..., 0])
                                 - np.arctan2(xy(feats)[..., 1], xy(feats)[..., 0]))))
    for i in range(2):  # one angle per window, within the range, shared by every pair and frame
        hand = turn[i][mask[i]]
        np.testing.assert_allclose(hand, hand[0, 0], atol=1e-4)
        assert abs(np.rad2deg(hand[0, 0])) <= AUGMENTATIONS["rotation"]["augment_rotation_degrees"]
    np.testing.assert_allclose(np.linalg.norm(xy(out), axis=-1), np.linalg.norm(xy(feats), axis=-1), rtol=1e-4)
    np.testing.assert_array_equal(out[..., 42:], feats[..., 42:])
    np.testing.assert_array_equal(out[0, :4], 0.0)


def test_augment_noise_and_scale():
    feats, mask = hand_windows()
    feats[..., 40:42] -= feats[np.arange(2), np.argmax(mask, 1), 40:42][:, None]  # movement 0 at the reference frame
    feats *= mask[..., None]
    out = feats.copy()
    augment(out, mask, EncoderSettings(**augmentation("noise,scale")), np.random.default_rng(2))
    ref = out[np.arange(2), np.argmax(mask, 1), 40:42]
    np.testing.assert_allclose(ref, 0.0, atol=1e-6)  # movement stays relative to the reference frame
    noise = out[..., :40] - feats[..., :40]
    assert 0 < np.abs(noise[mask]).max() < 5 * AUGMENTATIONS["noise"]["augment_noise"] * np.sqrt(2)
    np.testing.assert_array_equal(out[0, :4], 0.0)
    np.testing.assert_array_equal(out[..., 42:], feats[..., 42:])


def test_span_augmentation_varies_window_length_within_range():
    settings = dataclasses.replace(SETTINGS, **augmentation("speed"))
    (first, *_), (base, *_) = episodes(settings, n=1)[1], episodes(n=1)[1]
    assert [(s.video, s.end) for s in first.support_sources + first.query_sources] == \
        [(s.video, s.end) for s in base.support_sources + base.query_sources]  # selection draws come first
    assert first.background_sources == base.background_sources  # background windows keep their length
    starts = {b: a for _, a, b in SEGMENTS}
    lengths = []
    for ep in episodes(settings, n=50)[1]:
        for s, q in zip(ep.support_sources, ep.query_sources):
            plain = min(settings.window_headroom * (s.end - starts[s.end]) / FPS, settings.max_window_s)
            for src in (s, q):  # each window drawn independently around the support's length
                assert 0.8 * plain - 1e-9 <= src.seconds <= min(1.25 * plain, settings.max_window_s) + 1e-9
                lengths.append(src.seconds / plain)
    assert min(lengths) < 0.9 and max(lengths) > 1.1


def test_augmentation_names():
    assert augmentation("") == {}
    assert augmentation("all") == {k: v for d in AUGMENTATIONS.values() for k, v in d.items()}
    with pytest.raises(ValueError, match="unknown augmentation"):
        augmentation("blur")


def test_augmented_episodes_differ_from_plain_ones():
    settings = dataclasses.replace(SETTINGS, **augmentation("all"))
    plain, augmented = episodes(n=3)[1], episodes(settings, n=3)[1]
    assert any(not np.array_equal(p.support, a.support) for p, a in zip(plain, augmented))


def test_augment_batch_draws_per_window_and_skips_empty_windows():
    rng = np.random.default_rng(3)
    mask = np.ones((6, 32), bool)
    mask[2] = False  # a window without any hand
    feats = rng.normal(size=(6, 32, 44)).astype(np.float32) * mask[..., None]
    out = feats.copy()
    augment(out, mask, EncoderSettings(**augmentation("all")), np.random.default_rng(4))
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out[2], 0.0)  # empty window untouched
    np.testing.assert_array_equal(out[..., 42:], feats[..., 42:])  # size and presence never change
    xy = lambda f: f[:, 0, :2]  # first shape pair (columns 0-1) at frame 0, per window: [n, 2]
    turns = np.arctan2(xy(out)[:, 1], xy(out)[:, 0]) - np.arctan2(xy(feats)[:, 1], xy(feats)[:, 0])
    assert len(np.unique(np.round(np.delete(turns, 2), 3))) == 5  # every window its own draw
    empty = np.zeros((0, 32, 44), np.float32)
    augment(empty, np.zeros((0, 32), bool), EncoderSettings(**augmentation("all")), np.random.default_rng(0))


def test_mixed_sampler_dataset_weights_are_normalized():
    sampler = MixedSampler({"ipn": recordings()}, dataclasses.replace(SETTINGS, dataset_weights=(("ipn", 3.0),)), 0)
    np.testing.assert_allclose(sampler.weights, [1.0])


def test_dataset_weights_are_checked():
    with pytest.raises(ValueError, match="each training dataset"):
        EncoderSettings(train_gestures=("C1F", "C2F"), dataset_weights=(("asl", 1.0),))  # ipn missing
    with pytest.raises(ValueError, match="each training dataset"):
        EncoderSettings(train_gestures=("C1F", "C2F"), dataset_weights=(("ipn", 1.0), ("nope", 1.0)))
    EncoderSettings(train_gestures=("C1F", "C2F"), dataset_weights=(("ipn", 1.0), ("asl", 1.0)))  # extra: ignored
    with pytest.raises(ValueError, match="positive"):
        EncoderSettings(train_gestures=("C1F", "C2F"), dataset_weights=(("ipn", 0.0),))
    from gesture.encoder.presets import gestures
    s = EncoderSettings(train_gestures=gestures("asl_train+jester"), dataset_weights=(("asl", 0.7), ("jester", 0.3)))
    assert dict(s.dataset_weights) == {"asl": 0.7, "jester": 0.3}


def test_parse_weights():
    from gesture.encoder.train import parse_weights
    assert parse_weights("asl=0.7, jester=0.3") == (("asl", 0.7), ("jester", 0.3))
    assert parse_weights("") == ()
    with pytest.raises(ValueError, match="NAME=WEIGHT"):
        parse_weights("asl")


def test_evaluation_sets_drop_dataset_weights():
    from gesture.encoder.eval_sets import EvalSet, episode_settings
    from gesture.encoder.presets import gestures
    run = EncoderSettings(train_gestures=gestures("asl_train+jester"), dataset_weights=(("asl", 0.7), ("jester", 0.3)))
    zenodo = EvalSet("transfer/zenodo/5way", "zenodo", ("Z_U01",), ("Z01", "Z02", "Z03", "Z04", "Z05"), 5)
    assert episode_settings(zenodo, run).dataset_weights == ()  # used to fail: zenodo has no weight
