import csv
import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gesture.encoder import evaluate
from gesture.encoder.eval_sets import VALIDATION, people_recordings, sample_episodes, standard_sets
from gesture.encoder.evaluate import evaluate_run, prediction_rows, raw_distances
from gesture.encoder.report import report_run
from gesture.encoder.settings import EncoderSettings
from gesture.encoder.train import TrainSettings, train
from gesture.evaluation import EvalSettings

SETTINGS = EncoderSettings(num_validation_subjects=2)  # "different" validation queries need 2


def sources(episodes):
    return [(e.support_sources, e.query_sources) for e in episodes]


def test_sets_are_seeded_by_name_and_all_way(tiny_data):
    recs = people_recordings("val", SETTINGS, data_dir=tiny_data)
    small = dataclasses.replace(VALIDATION, episodes=5)
    first, again = sample_episodes(small, SETTINGS, recs), sample_episodes(small, SETTINGS, recs)
    assert sources(first) == sources(again)
    renamed = dataclasses.replace(small, name="other")
    assert sources(sample_episodes(renamed, SETTINGS, recs)) != sources(first)
    assert all(set(e.gestures) == set(EvalSettings().gestures) for e in first)  # all-way, held-out
    for e in first:  # cross-person queries
        assert all(s.video[:4] != q.video[:4] for s, q in zip(e.support_sources, e.query_sources))


def test_fit_set_mirrors_training(tiny_data):
    settings = dataclasses.replace(SETTINGS, drift_directions=4)
    fit = dataclasses.replace(standard_sets(settings)[0], episodes=20)
    episodes = sample_episodes(fit, settings, people_recordings("train", settings, data_dir=tiny_data))
    assert all(len(e.gestures) == settings.episode_gestures for e in episodes)
    assert any("+drift" in g for e in episodes for g in e.gestures)


def test_standard_sets_keep_test_subjects_out_unless_asked():
    assert not any(s.people == "test" for s in standard_sets(SETTINGS))
    assert sum(s.people == "test" for s in standard_sets(SETTINGS, test=True)) == 4


def test_raw_distances_by_hand():
    rng = np.random.default_rng(0)
    ep = SimpleNamespace(support=rng.normal(size=(3, 4, 2)), query=rng.normal(size=(3, 4, 2)))
    expected = [[((ep.query[i] - ep.support[k]) ** 2).sum() for k in range(3)] for i in range(3)]
    np.testing.assert_allclose(raw_distances([ep])[0], expected)


def test_prediction_rows():
    ep = SimpleNamespace(gestures=("A", "B", "C"))
    d = np.array([[[1.0, 0.5, 2.0],   # A's nearest is B
                   [3.0, 0.2, 0.4],   # B correct; nearest other is C
                   [0.9, 0.8, 0.1]]])  # C correct
    rows = list(prediction_rows("s", "m", [ep], d))
    assert [r["predicted"] for r in rows] == ["B", "B", "C"]
    assert [r["own_distance"] for r in rows] == [1.0, 0.2, 0.1]
    assert [r["nearest_other"] for r in rows] == [0.5, 0.4, 0.8]


@pytest.fixture
def tiny_run(tmp_path, tiny_data):
    run = tmp_path / "run"
    ts = TrainSettings(steps=2, episodes_per_step=2, validate_every=1, validation_episodes=3)
    train(SETTINGS, ts, run, data_dir=tiny_data, device=torch.device("cpu"))
    return run


def test_evaluate_report_and_baseline_cache(tmp_path, tiny_data, tiny_run, monkeypatch):
    kwargs = dict(data_dir=tiny_data, cache_dir=tmp_path / "cache", device=torch.device("cpu"), episodes=4)
    out = evaluate_run(tiny_run, **kwargs)
    assert out == tiny_run / "eval" / "step_00002"
    rows = list(csv.DictReader(open(out / "predictions.csv")))
    names = [s.name for s in standard_sets(SETTINGS)]
    methods = {"encoder", "raw", "dtw", *(f"untrained_{s}" for s in evaluate.UNTRAINED_SEEDS)}
    assert {(r["set"], r["method"]) for r in rows} == {(n, m) for n in names for m in methods}
    sets = {r["set"]: r for r in csv.DictReader(open(out / "sets.csv"))}
    assert sets["val/trained/same"]["way"] == "7" and sets["val/heldout/same"]["way"] == "5"

    before = (out / "predictions.csv").read_text()
    monkeypatch.setattr(evaluate, "dtw_distances", lambda episodes: pytest.fail("baseline cache missed"))
    evaluate_run(tiny_run, **kwargs)
    assert (out / "predictions.csv").read_text() == before

    report = report_run(tiny_run)
    summary = (report / "summary.md").read_text()
    assert all(f"`{n}`" in summary for n in names)
    assert (report / "curves.png").exists() and (report / "confusion_val_heldout_different.png").exists()


def test_report_reads_old_metrics(tiny_run):
    path = tiny_run / "metrics.csv"
    rows = list(csv.DictReader(open(path)))
    old = ["step", "train_proto", "train_bg", "val_proto", "val_bg", "val_accuracy", "val_rejection", "seconds"]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, old, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    assert (report_run(tiny_run) / "curves.png").exists()  # no evaluation and no fit_* columns
