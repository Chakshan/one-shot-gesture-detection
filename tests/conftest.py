import numpy as np
import pytest

from gesture.data.recording import Recording, VideoInfo, save_recording, save_video_index

GESTURES = ("C1F", "C2F", "2C1", "2C2", "ZIN", "ZOT", "GRB", "TUP", "TDN", "TLT", "TRT", "OP2")


def every_gesture_recording(video, subject, seed):
    """Every gesture once (30 frames), separated by 60 non-gesture frames; a random hand per frame."""
    segments, t = [("NOG", 0, 90)], 90
    for code in GESTURES:
        segments += [(code, t, t + 30), ("NOG", t + 30, t + 90)]
        t += 90
    landmarks = np.random.default_rng(seed).uniform(0.3, 0.7, (t, 21, 3)).astype(np.float32)
    return Recording(video, subject, landmarks, np.ones(t, bool), np.array([(a, b) for _, a, b in segments], np.int32),
                     np.array([code for code, _, _ in segments]), (640, 480))


@pytest.fixture
def tiny_data(tmp_path):
    """Data dir with 4 training-split subjects x 2 videos of `every_gesture_recording`."""
    data, videos = tmp_path / "data", []
    for k in range(4):
        for j in range(2):
            rec = every_gesture_recording(f"S{k}_1_R_#{j}", f"S{k}_1", seed=10 * k + j)
            save_recording(rec, "raw", data)
            videos.append(VideoInfo(rec.video, rec.subject, "train", rec.num_frames))
    save_video_index(videos, data)
    return data
