import csv
import json

import torch

from conftest import ASL_ONLY, MIXED

from gesture.encoder.train import TrainSettings, load_checkpoint, train


def test_train_smoke(tmp_path, tiny_dirs):
    ts = TrainSettings(steps=4, episodes_per_step=2, validate_every=2, validation_episodes=3)
    run = tmp_path / "run"
    model = train(ASL_ONLY, ts, run, data_dirs=tiny_dirs, device=torch.device("cpu"))

    config = json.loads((run / "settings.json").read_text())
    assert config["train_settings"]["steps"] == 4
    assert config["logged_sets"] == ["fit/asl", "val/asl/20way"]
    assert set(config["git"]) == {"commit", "dirty"} and isinstance(config["git"]["dirty"], bool)
    rows = list(csv.DictReader(open(run / "metrics.csv")))
    assert [int(r["step"]) for r in rows] == [0, 2, 4]
    assert list(rows[0]) == ["step", "train_proto", "train_bg", "fit_asl_proto", "fit_asl_accuracy",
                             "val_asl_20way_proto", "val_asl_20way_accuracy", "seconds"]
    assert all(0.0 <= float(r[f"{p}_accuracy"]) <= 1.0 for r in rows for p in ("fit_asl", "val_asl_20way"))

    reloaded, reloaded_settings = load_checkpoint(run / "step_00004.pt")
    assert reloaded_settings == ASL_ONLY
    x, mask = torch.randn(3, 32, 44), torch.ones(3, 32, dtype=torch.bool)
    torch.testing.assert_close(reloaded(x, mask), model(x, mask))


def test_train_on_two_datasets_logs_a_fit_set_per_dataset(tmp_path, tiny_dirs):
    ts = TrainSettings(steps=2, episodes_per_step=4, validate_every=2, validation_episodes=3)
    train(MIXED, ts, tmp_path / "run", data_dirs=tiny_dirs, device=torch.device("cpu"))
    config = json.loads((tmp_path / "run" / "settings.json").read_text())
    assert config["logged_sets"] == ["fit/ipn", "fit/asl", "val/asl/20way"]
    _, settings = load_checkpoint(tmp_path / "run" / "step_00002.pt")
    assert settings == MIXED


def test_train_with_position_and_trimmed_asl(tmp_path, tiny_dirs):
    import dataclasses
    from gesture.encoder.sampler import RecordingPool
    settings = dataclasses.replace(ASL_ONLY, position=True, asl_trim=1.5)
    assert settings.num_features == 46
    pool = RecordingPool(settings, data_dirs=tiny_dirs)
    plain = RecordingPool(ASL_ONLY, data_dirs=tiny_dirs)
    trimmed, original = pool.split("asl", "train")[0], plain.split("asl", "train")[0]
    assert len(trimmed.labels) >= len(original.labels)  # signs may only shrink, never vanish
    assert set(trimmed.labels) == set(original.labels)
    ts = TrainSettings(steps=2, episodes_per_step=2, validate_every=2, validation_episodes=3)
    model = train(settings, ts, tmp_path / "run", data_dirs=tiny_dirs, device=torch.device("cpu"))
    reloaded, reloaded_settings = load_checkpoint(tmp_path / "run" / "step_00002.pt")
    assert reloaded_settings == settings
    x, mask = torch.randn(3, 32, 46), torch.ones(3, 32, dtype=torch.bool)
    torch.testing.assert_close(reloaded(x, mask), model(x, mask))
