import numpy as np
import pytest

from gesture.data.recording import Recording, VideoInfo, save_recording, save_video_index
from gesture.encoder.presets import PRESETS
from gesture.encoder.settings import EncoderSettings

ASL_TRAIN = PRESETS["asl_train"][:8]
ASL_ONLY = EncoderSettings(train_gestures=ASL_TRAIN)
"""Settings for `tiny_dirs`: an ASL-only run."""
MIXED = EncoderSettings(train_gestures=ASL_TRAIN + PRESETS["ipn12"])
"""Settings for `tiny_dirs`: ASL plus IPN gestures (like the seen-gesture reference encoder)."""


def every_gesture_recording(video, subject, seed, gestures, idle, image_size):
    """Every gesture once (30 frames), separated by 60 idle frames; a random hand per frame."""
    segments, t = [(idle, 0, 90)], 90
    for code in gestures:
        segments += [(code, t, t + 30), (idle, t + 30, t + 90)]
        t += 90
    landmarks = np.random.default_rng(seed).uniform(0.3, 0.7, (t, 21, 3)).astype(np.float32)
    return Recording(video, subject, landmarks, np.ones(t, bool), np.array([(a, b) for _, a, b in segments], np.int32),
                     np.array([code for code, _, _ in segments]), image_size)


def write_dataset(folder, prefix, splits, idle, image_size=(640, 480)):
    """``splits``: split -> (number of subjects, gestures); one `every_gesture_recording` per subject."""
    videos, k = [], 0
    for split, (subjects, gestures) in splits.items():
        for _ in range(subjects):
            rec = every_gesture_recording(f"{prefix}{k}_v", f"{prefix}{k}", 10 * k, gestures, idle, image_size)
            save_recording(rec, "raw", folder)
            videos.append(VideoInfo(rec.video, rec.subject, split, rec.num_frames))
            k += 1
    save_video_index(videos, folder)
    return folder


@pytest.fixture
def tiny_dirs(tmp_path):
    """Tiny ASL (train / val / test signers with their pools), IPN (NOG background) and Zenodo data dirs."""
    return {
        "asl": write_dataset(tmp_path / "asl", "A_P", {"train": (3, ASL_TRAIN), "val": (2, PRESETS["asl_val"]),
                                                       "test": (2, PRESETS["asl_test"])}, idle="A00"),
        "ipn": write_dataset(tmp_path / "ipn", "S", {"train": (3, PRESETS["ipn12"]), "test": (1, PRESETS["ipn12"])},
                             idle="NOG"),
        "zenodo": write_dataset(tmp_path / "zenodo", "Z_U", {"train": (2, PRESETS["zenodo"])}, idle="Z00",
                                image_size=(1920, 1080)),
    }
