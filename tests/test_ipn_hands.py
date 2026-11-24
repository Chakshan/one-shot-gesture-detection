import numpy as np
import pytest

from gesture.data.ipn_hands import build_recording, check_classes, parse_segments, pick_hand, subject_of


def hand(label, wrist=(0.5, 0.5), knuckle=(0.5, 0.4)):
    """A hand whose size is set by the wrist (0) and middle-finger knuckle (9) positions."""
    landmarks = {str(i): [0.5, 0.45, 0.0] for i in range(21)}
    landmarks["0"] = [*wrist, 0.0]
    landmarks["9"] = [*knuckle, 0.0]
    return {"handedness": label, "landmarks": landmarks}


def test_parse_segments_converts_to_zero_based_end_exclusive():
    bounds, labels = parse_segments("0, 1, 40\n12, 41, 72\n")
    np.testing.assert_array_equal(bounds, [[0, 40], [40, 72]])
    assert bounds.dtype == np.int32
    assert labels.tolist() == ["NOG", "ZIN"]


def test_check_classes():
    rows = ["id,code,gesture", "0,NOG,Non-gesture", "1,P1F,x", "2,P2F,x", "3,C1F,x", "4,C2F,x", "5,TUP,x",
            "6,TDN,x", "7,TLT,x", "8,TRT,x", "9,OP2,x", "10,2C1,x", "11,2C2,x", "12,ZIN,x", "13,ZOT,x", "14,GRB,x"]
    check_classes("\n".join(rows))
    rows[5], rows[6] = rows[6], rows[5]
    with pytest.raises(ValueError, match="classes.txt"):
        check_classes("\n".join(rows))


def test_pick_hand_no_hands():
    assert pick_hand([]) is None


def test_pick_hand_lone_hand_taken_whatever_its_label():
    left = hand("Left")
    assert pick_hand([left]) is left


def test_pick_hand_two_hands_takes_bigger():
    small = hand("Right", knuckle=(0.5, 0.45))
    big = hand("Right", knuckle=(0.5, 0.3))
    assert pick_hand([small, big]) is big
    assert pick_hand([big, small]) is big


def test_pick_hand_measures_size_in_pixels():
    # 0.1 of the width (64 px) is bigger than 0.11 of the height (52.8 px) in a 640x480 image.
    wide = hand("Right", knuckle=(0.6, 0.5))
    tall = hand("Left", knuckle=(0.5, 0.39))
    assert pick_hand([tall, wide]) is wide


def test_build_recording():
    video = "1CM1_1_R_#217"
    frames = {
        f"{video}_000001.jpg": {"hand_landmarks": [hand("Right")]},
        f"{video}_000002.jpg": {"hand_landmarks": []},
        f"{video}_000003.jpg": {"hand_landmarks": [hand("Left")]},
    }
    rec = build_recording(video, 3, frames, *parse_segments("0, 1, 3"))
    np.testing.assert_array_equal(rec.present, [True, False, True])
    assert np.isnan(rec.landmarks[1]).all()
    np.testing.assert_allclose(rec.landmarks[0, 9], [0.5, 0.4, 0.0])
    assert rec.subject == "1CM1_1" and rec.image_size == (640, 480)


def test_build_recording_rejects_missing_frames():
    video = "1CM1_1_R_#217"
    frames = {f"{video}_000001.jpg": {"hand_landmarks": []}}
    with pytest.raises(ValueError, match="missing"):
        build_recording(video, 2, frames, *parse_segments("0, 1, 2"))


def test_subject_of():
    assert subject_of("1CM42_11_R_#205") == "1CM42_11"


def test_parse_segments_rejects_unknown_class():
    with pytest.raises(ValueError, match="class id"):
        parse_segments("15, 1, 40")
