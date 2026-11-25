import numpy as np
import pytest

from gesture.data.recording import Recording, VideoInfo, save_recording, save_video_index
from gesture.encoder.presets import PRESETS
from gesture.encoder.settings import EncoderSettings

GESTURES = PRESETS["ipn7"] + PRESETS["ipn_test"]
ZENODO_GESTURES = PRESETS["zenodo_strict"] + ("Z09", "Z10", "Z12")
IPN_ONLY = EncoderSettings(validation_subjects=(("ipn", 2),), heldout_gestures=PRESETS["ipn_test"])
"""Settings for `tiny_data` ("different" validation queries need 2 validation subjects)."""
MIXED = EncoderSettings(train_gestures=PRESETS["ipn7"] + PRESETS["zenodo_strict"], heldout_gestures=PRESETS["heldout"],
                        validation_subjects=(("ipn", 2), ("zenodo", 2)))
"""Settings for `tiny_data` plus `tiny_zenodo`."""


def every_gesture_recording(video, subject, seed, gestures=GESTURES, idle="NOG", image_size=(640, 480)):
    """Every gesture once (30 frames), separated by 60 idle frames; a random hand per frame."""
    segments, t = [(idle, 0, 90)], 90
    for code in gestures:
        segments += [(code, t, t + 30), (idle, t + 30, t + 90)]
        t += 90
    landmarks = np.random.default_rng(seed).uniform(0.3, 0.7, (t, 21, 3)).astype(np.float32)
    return Recording(video, subject, landmarks, np.ones(t, bool), np.array([(a, b) for _, a, b in segments], np.int32),
                     np.array([code for code, _, _ in segments]), image_size)


def write_dataset(folder, prefix, **recording_args):
    """4 training-split subjects x 2 videos of `every_gesture_recording`."""
    videos = []
    for k in range(4):
        for j in range(2):
            rec = every_gesture_recording(f"{prefix}{k}_1_R_#{j}", f"{prefix}{k}_1", seed=10 * k + j, **recording_args)
            save_recording(rec, "raw", folder)
            videos.append(VideoInfo(rec.video, rec.subject, "train", rec.num_frames))
    save_video_index(videos, folder)
    return folder


@pytest.fixture
def tiny_data(tmp_path):
    """IPN-like data dir (every IPN training and test gesture)."""
    return write_dataset(tmp_path / "ipn", "S")


@pytest.fixture
def tiny_zenodo(tmp_path):
    """Zenodo-like data dir (the strict training classes and Zenodo's held-out ones, ``Z00`` idle)."""
    return write_dataset(tmp_path / "zenodo", "Z_U", gestures=ZENODO_GESTURES, idle="Z00", image_size=(1920, 1080))
