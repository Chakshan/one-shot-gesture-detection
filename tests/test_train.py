import csv
import json

import torch

from conftest import IPN_ONLY, MIXED

from gesture.encoder.train import TrainSettings, load_checkpoint, train


def test_train_smoke(tmp_path, tiny_data):
    settings = IPN_ONLY
    ts = TrainSettings(steps=4, episodes_per_step=2, validate_every=2, validation_episodes=3)
    run = tmp_path / "run"
    model = train(settings, ts, run, data_dirs={"ipn": tiny_data}, device=torch.device("cpu"))

    config = json.loads((run / "settings.json").read_text())
    assert config["train_settings"]["steps"] == 4
    assert config["logged_sets"] == ["fit", "val/ipn/heldout/different"]
    rows = list(csv.DictReader(open(run / "metrics.csv")))
    assert [int(r["step"]) for r in rows] == [0, 2, 4]
    assert all(0.0 <= float(r[f"{p}_accuracy"]) <= 1.0 for r in rows for p in ("fit", "val_ipn_heldout_different"))

    reloaded, reloaded_settings = load_checkpoint(run / "step_00004.pt")
    assert reloaded_settings == settings
    x, mask = torch.randn(3, 32, 44), torch.ones(3, 32, dtype=torch.bool)
    torch.testing.assert_close(reloaded(x, mask), model(x, mask))


def test_train_on_two_datasets_logs_both_heldout_sets(tmp_path, tiny_data, tiny_zenodo):
    ts = TrainSettings(steps=2, episodes_per_step=4, validate_every=2, validation_episodes=3)
    train(MIXED, ts, tmp_path / "run", data_dirs={"ipn": tiny_data, "zenodo": tiny_zenodo}, device=torch.device("cpu"))
    config = json.loads((tmp_path / "run" / "settings.json").read_text())
    assert config["logged_sets"] == ["fit", "val/ipn/heldout/different", "val/zenodo/heldout/different"]
    _, settings = load_checkpoint(tmp_path / "run" / "step_00002.pt")
    assert settings == MIXED  # nested tuples (validation_subjects) survive the JSON round trip
