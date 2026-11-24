import numpy as np
import pytest

from gesture.data.recording import (Recording, VideoInfo, list_videos, load_recording, recording_path,
                                    save_recording, save_video_index)


def make_recording(num_frames=6, present=None, segments=(("NOG", 0, 2), ("TUP", 2, 6)), image_size=(640, 480)):
    present = np.ones(num_frames, bool) if present is None else np.asarray(present, bool)
    landmarks = np.random.default_rng(0).random((num_frames, 21, 3), dtype=np.float32)
    landmarks[~present] = np.nan
    bounds = np.array([(a, b) for _, a, b in segments], np.int32).reshape(-1, 2)
    labels = np.array([code for code, _, _ in segments], dtype=str)
    return Recording("1CM1_1_R_#217", "1CM1_1", landmarks, present, bounds, labels, image_size)


def test_valid_recording_is_read_only():
    rec = make_recording()
    assert rec.num_frames == 6
    with pytest.raises(ValueError):
        rec.landmarks[0, 0, 0] = 1.0


def test_unlabeled_recording_allowed():
    assert len(make_recording(segments=()).bounds) == 0


@pytest.mark.parametrize("segments", [
    (("NOG", 1, 2), ("TUP", 2, 6)),  # does not start at frame 0
    (("NOG", 0, 2), ("TUP", 2, 5)),  # does not reach the last frame
    (("NOG", 0, 2), ("TUP", 3, 6)),  # gap
    (("NOG", 0, 3), ("TUP", 2, 6)),  # overlap
])
def test_bad_segments_rejected(segments):
    with pytest.raises(ValueError, match="Invalid Recording"):
        make_recording(segments=segments)


def test_nan_must_match_present():
    rec_args = make_recording()
    landmarks = np.array(rec_args.landmarks)
    landmarks[0, 3, 1] = np.nan  # partly-NaN frame marked present
    with pytest.raises(ValueError, match="NaN"):
        Recording(rec_args.video, rec_args.subject, landmarks, np.array(rec_args.present),
                  np.array(rec_args.bounds), np.array(rec_args.labels), rec_args.image_size)


@pytest.mark.parametrize("image_size", [(640,), (0, 480), (640.5, 480)])
def test_bad_image_size_rejected(image_size):
    with pytest.raises(ValueError, match="image_size"):
        make_recording(image_size=image_size)


def test_labels_must_match_bounds():
    rec = make_recording()
    with pytest.raises(ValueError, match="labels"):
        Recording(rec.video, rec.subject, np.array(rec.landmarks), np.array(rec.present), np.array(rec.bounds),
                  np.array(["NOG"]), rec.image_size)


def test_save_load_round_trip(tmp_path):
    rec = make_recording(present=[1, 0, 1, 1, 0, 1])
    save_recording(rec, "raw", tmp_path)
    loaded = load_recording(rec.video, "raw", tmp_path)
    assert loaded.subject == rec.subject
    np.testing.assert_array_equal(loaded.landmarks, rec.landmarks)  # NaNs compare equal here
    np.testing.assert_array_equal(loaded.present, rec.present)
    np.testing.assert_array_equal(loaded.bounds, rec.bounds)
    np.testing.assert_array_equal(loaded.labels, rec.labels)
    assert loaded.image_size == rec.image_size
    with pytest.raises(FileNotFoundError):
        load_recording(rec.video, "corrected", tmp_path)
    with pytest.raises(ValueError):
        load_recording(rec.video, "oracle", tmp_path)


def test_old_format_file_explains_how_to_rebuild(tmp_path):
    rec = make_recording()
    path = recording_path(rec.video, "raw", tmp_path)
    path.parent.mkdir(parents=True)
    np.savez_compressed(path, subject=np.array(rec.subject), landmarks=rec.landmarks, present=rec.present,
                        segments=np.zeros((0, 3), np.int32))
    with pytest.raises(ValueError, match="prepare-data"):
        load_recording(rec.video, "raw", tmp_path)


def test_video_index_round_trip(tmp_path):
    videos = [VideoInfo("1CM1_1_R_#217", "1CM1_1", "test", 3987)]
    save_video_index(videos, tmp_path)
    assert list_videos(tmp_path) == videos
