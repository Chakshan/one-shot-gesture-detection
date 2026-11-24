import csv
import json

import torch

from gesture.encoder.settings import EncoderSettings
from gesture.encoder.train import TrainSettings, load_checkpoint, train


def test_train_smoke(tmp_path, tiny_data):
    data = tiny_data
    settings = EncoderSettings(num_validation_subjects=2)  # "different" validation queries need 2
    ts = TrainSettings(steps=4, episodes_per_step=2, validate_every=2, validation_episodes=3)
    run = tmp_path / "run"
    model = train(settings, ts, run, data_dir=data, device=torch.device("cpu"))

    assert json.loads((run / "settings.json").read_text())["train_settings"]["steps"] == 4
    rows = list(csv.DictReader(open(run / "metrics.csv")))
    assert [int(r["step"]) for r in rows] == [0, 2, 4]
    assert all(0.0 <= float(r[f"{p}_accuracy"]) <= 1.0 for r in rows for p in ("fit", "val"))

    reloaded, reloaded_settings = load_checkpoint(run / "step_00004.pt")
    assert reloaded_settings == settings
    x, mask = torch.randn(3, 32, 44), torch.ones(3, 32, dtype=torch.bool)
    torch.testing.assert_close(reloaded(x, mask), model(x, mask))
