import csv
import json

import numpy as np
import torch

from gesture.data.ipn_hands import save_recording, save_video_index
from gesture.data.recording import CLASS_CODES, Recording, VideoInfo
from gesture.encoder.settings import EncoderSettings
from gesture.encoder.train import TrainSettings, load_checkpoint, train

GESTURES = ("C1F", "C2F", "2C1", "2C2", "ZIN", "ZOT", "GRB", "TUP", "TDN", "TLT", "TRT", "OP2")


def recording(video, subject, seed):
    """Every gesture once (30 frames), separated by 60 non-gesture frames; a random hand per frame."""
    segments, t = [(0, 0, 90)], 90
    for code in GESTURES:
        segments += [(CLASS_CODES.index(code), t, t + 30), (0, t + 30, t + 90)]
        t += 90
    landmarks = np.random.default_rng(seed).uniform(0.3, 0.7, (t, 21, 3)).astype(np.float32)
    return Recording(video, subject, landmarks, np.ones(t, bool), np.array(segments, np.int32))


def test_train_smoke(tmp_path):
    data, videos = tmp_path / "data", []
    for k in range(4):  # 4 training subjects x 2 videos; one becomes the validation subject
        for j in range(2):
            rec = recording(f"S{k}_1_R_#{j}", f"S{k}_1", seed=10 * k + j)
            save_recording(rec, "raw", data)
            videos.append(VideoInfo(rec.video, rec.subject, "train", rec.num_frames))
    save_video_index(videos, data)

    settings = EncoderSettings(num_validation_subjects=1)
    ts = TrainSettings(steps=4, episodes_per_step=2, validate_every=2, validation_episodes=3)
    run = tmp_path / "run"
    model = train(settings, ts, run, data_dir=data, device=torch.device("cpu"))

    assert json.loads((run / "settings.json").read_text())["train_settings"]["steps"] == 4
    rows = list(csv.DictReader(open(run / "metrics.csv")))
    assert [int(r["step"]) for r in rows] == [0, 2, 4]
    assert all(0.0 <= float(r["val_accuracy"]) <= 1.0 for r in rows)

    reloaded, reloaded_settings = load_checkpoint(run / "step_00004.pt")
    assert reloaded_settings == settings
    x, mask = torch.randn(3, 32, 44), torch.ones(3, 32, dtype=torch.bool)
    torch.testing.assert_close(reloaded(x, mask), model(x, mask))
