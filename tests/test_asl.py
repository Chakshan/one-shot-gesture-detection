import csv

import numpy as np
from test_zenodo import hand

from gesture.data.asl import (build_recording, convert, mirror_left, resample_indices, select_glosses, split_of,
                              two_hand_share)
from gesture.data.datasets import ASL, dataset_of
from gesture.data.recording import list_videos, load_recording


def test_resample_indices():
    np.testing.assert_array_equal(resample_indices(np.array([0, 33, 67, 100, 133.0])), [0, 1, 2, 3, 4])  # 30 fps: identity
    np.testing.assert_array_equal(resample_indices(np.array([0, 60, 120, 180.0])), [0, 1, 1, 2, 2, 3])  # 16.7 fps
    np.testing.assert_array_equal(resample_indices(np.array([0, 33.1, 66.2, 99.3, 132.5])), [0, 1, 2, 3, 4])
    np.testing.assert_array_equal(resample_indices(np.arange(7) * 1000 / 60), [0, 2, 4, 6])  # 60 fps
    np.testing.assert_array_equal(resample_indices(np.array([0.0])), [0])


def clip(hand_frames=range(2, 5), frames=8, two_hand_frames=(3,)):
    """One hand in ``hand_frames`` (labelled Right); a second, larger hand (labelled Left) in ``two_hand_frames``."""
    hands = np.full((frames, 2, 21, 3), np.nan, np.float32)
    handedness = np.full((frames, 2), "", dtype="<U5")
    for t in hand_frames:
        hands[t, 0], handedness[t, 0] = hand(), "Right"
    for t in two_hand_frames:
        hands[t, 1], handedness[t, 1] = hand(scale=1.3, x=0.4), "Left"
    return {"hands": hands, "handedness": handedness, "timestamps_ms": np.arange(frames) * 1000 / 30,
            "image_width": np.array(640), "image_height": np.array(480)}


def test_build_recording():
    rec, degenerate = build_recording(clip(), "123-NOT INTERESTED", "AGE", "P7")
    assert (rec.video, rec.subject, rec.image_size, degenerate) == ("A_123-NOT_INTERESTED", "A_P7", (640, 480), 0)
    np.testing.assert_array_equal(rec.bounds, [[0, 2], [2, 5], [5, 8]])
    assert rec.labels.tolist() == ["A00", "A_AGE", "A00"]
    np.testing.assert_allclose(rec.landmarks[3], hand(scale=1.3, x=0.4))  # the larger hand
    assert build_recording(clip(hand_frames=[], two_hand_frames=[]), "v", "AGE", "P7")[0] is None


def test_mirror_left_flips_by_majority_label_of_the_kept_hand():
    c = clip(hand_frames=range(2, 6), two_hand_frames=(3,))  # kept hands: Right, Left (larger), Right, Right
    out, flipped = mirror_left(c)
    assert not flipped and out["hands"] is c["hands"]
    c["handedness"][4:6, 0] = "Left"  # now 3 of 4 kept hands are Left
    out, flipped = mirror_left(c)
    assert flipped
    np.testing.assert_allclose(out["hands"][..., 0], 1 - c["hands"][..., 0])
    np.testing.assert_array_equal(out["hands"][..., 1:], c["hands"][..., 1:])
    c["handedness"][4, 0] = "Right"  # 2 of 4: a tie is not mirrored
    assert not mirror_left(c)[1]


def test_two_hand_share():
    assert two_hand_share(clip(hand_frames=range(2, 6), two_hand_frames=(3,))) == 0.25
    assert two_hand_share(clip(hand_frames=[], two_hand_frames=[])) == 0.0


def write_extracted(root, rows):
    """An extraction folder with ``(video, split, gloss, sign_type, two_hand_frames)`` rows."""
    for video, split, gloss, sign_type, two in rows:
        (root / split).mkdir(parents=True, exist_ok=True)
        np.savez(root / split / f"{video}.npz", **clip(hand_frames=range(2, 6), two_hand_frames=two))
    with (root / "index.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["video", "split", "gloss", "participant", "sign_type"])
        writer.writerows((v, s, g, "P1", t) for v, s, g, t, _ in rows)


def test_select_glosses_drops_two_handed_on_train_and_val_only(tmp_path):
    write_extracted(tmp_path, [
        ("a", "train", "AGE", "OneHanded", ()), ("b", "val", "AGE", "OneHanded", (3,)),  # median share 0.125
        ("c", "train", "SHIRT1", "OneHanded", (2, 3, 4)), ("d", "val", "SHIRT1", "OneHanded", (2, 3)),  # 0.625
        ("e", "test", "LIBRARY", "OneHanded", ()),  # test clips never decide
        ("f", "train", "EVEN", "SymmetricalOrAlternating", ())])
    assert select_glosses(tmp_path) == ["AGE"]


def test_convert_keeps_kept_one_handed_glosses_from_every_split(tmp_path):
    write_extracted(tmp_path / "extracted", [
        ("a", "train", "AGE", "OneHanded", ()), ("b", "val", "AGE", "OneHanded", ()),
        ("c", "test", "AGE", "OneHanded", ()), ("d", "train", "SHIRT1", "OneHanded", ()),  # not in asl_glosses.txt
        ("e", "train", "AGE", "SymmetricalOrAlternating", ())])
    convert(tmp_path)
    assert [(v.video, v.split) for v in list_videos(tmp_path)] == [("A_a", "train"), ("A_b", "val"), ("A_c", "test")]
    assert load_recording("A_c", "raw", tmp_path).labels.tolist() == ["A00", "A_AGE", "A00"]


def test_split_of_moves_listed_test_signers_to_train():
    assert split_of({"split": "test", "participant": "P18"}) == "train"
    assert split_of({"split": "test", "participant": "P17"}) == "test"
    assert split_of({"split": "val", "participant": "P18"}) == "val"


def test_asl_codes():
    assert len(ASL.classes) == 1 + 918
    assert dataset_of("A_AGE") is ASL and "A_SHIRT1" not in ASL.classes


def test_asl_pools_split_by_family():
    from gesture.encoder.presets import PRESETS, asl_family, asl_pools
    train, val, test = (set(PRESETS[k]) for k in ("asl_train", "asl_val", "asl_test"))
    assert len(val) == len(test) == 50 and len(train) + len(val) + len(test) <= len(ASL.classes) - 1
    families = [{asl_family(c) for c in s} for s in (train, val, test)]
    assert not (families[0] & families[1] or families[0] & families[2] or families[1] & families[2])
    assert len(families[1]) == len(families[2]) == 50  # one variant per drawn family
    assert asl_pools() == {k: PRESETS[k] for k in ("asl_train", "asl_val", "asl_test")}  # deterministic
    assert asl_family("A_CARROT2") == asl_family("A_CARROT") == "A_CARROT"
    assert asl_family("A_TOOTHBRUSH-CA") == "A_TOOTHBRUSH"


def sign_recording(ys, sign=(2, 18), frames=20):
    """A hand whose wrist height (normalized y) follows ``ys`` frame by frame; one A_AGE sign at ``sign``."""
    from gesture.data.recording import Recording
    landmarks = np.stack([raised_hand(y) for y in ys]).astype(np.float32)
    a, b = sign
    return Recording("v", "s", landmarks, np.ones(frames, bool), np.array([[0, a], [a, b], [b, frames]], np.int32),
                     np.array(["A00", "A_AGE", "A00"]), (640, 480))


def raised_hand(y_shift=0.0):
    """Wrist at (0.5, y_shift); hand size 0.1 image heights (wrist to middle knuckle)."""
    lm = np.zeros((21, 3), np.float32)
    lm[:, 0], lm[:, 1] = 0.5, y_shift
    lm[9, 1] -= 0.1
    lm[5, 0] -= 0.02
    lm[17, 0] += 0.02
    return lm


def test_trim_sign_drops_the_rise_and_the_drop():
    from gesture.data.asl import trim_sign
    ys = [0.95, 0.95, 0.95, 0.8, 0.65, 0.55] + [0.45] * 8 + [0.55, 0.65, 0.8, 0.95, 0.95, 0.95]
    trimmed = trim_sign(sign_recording(ys), 1.5)  # keep wrist y <= 0.45 + 1.5 * 0.1
    np.testing.assert_array_equal(trimmed.bounds, [[0, 5], [5, 15], [15, 20]])
    assert trimmed.labels.tolist() == ["A00", "A_AGE", "A00"]
    np.testing.assert_array_equal(trimmed.landmarks, sign_recording(ys).landmarks)  # landmarks untouched
    whole = trim_sign(sign_recording(ys), 10.0)  # everything is near the top: the sign keeps all its frames
    np.testing.assert_array_equal(whole.bounds, [[0, 2], [2, 18], [18, 20]])


def test_trim_sign_keeps_too_short_signs_whole():
    from gesture.data.asl import trim_sign
    ys = [0.95] * 9 + [0.3] + [0.95] * 10  # only one frame near the top
    np.testing.assert_array_equal(trim_sign(sign_recording(ys), 1.0).bounds, [[0, 2], [2, 18], [18, 20]])
