import csv
import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from conftest import IPN_ONLY, MIXED

from gesture.data.datasets import dataset_of
from gesture.encoder import evaluate
from gesture.encoder.eval_sets import episode_settings, logged_sets, sample_episodes, standard_sets
from gesture.encoder.evaluate import evaluate_run, prediction_rows, raw_distances
from gesture.encoder.report import report_run
from gesture.encoder.sampler import RecordingPool
from gesture.encoder.train import TrainSettings, train


def sources(episodes):
    return [(e.support_sources, e.query_sources) for e in episodes]


def by_name(settings, name, **changes):
    return dataclasses.replace(next(s for s in standard_sets(settings) if s.name == name), **changes)


def test_standard_sets_per_dataset():
    names = [s.name for s in standard_sets(MIXED)]
    assert names == ["fit"] + [f"val/{d}/{g}/{q}" for d in ("ipn", "zenodo") for g in ("trained", "heldout")
                               for q in ("same", "different")]
    assert [s.name for s in standard_sets(IPN_ONLY)] == ["fit", "val/ipn/trained/same", "val/ipn/trained/different",
                                                         "val/ipn/heldout/same", "val/ipn/heldout/different"]
    assert [s.name for s in logged_sets(MIXED)] == ["fit", "val/ipn/heldout/different", "val/zenodo/heldout/different"]
    test_sets = [s for s in standard_sets(MIXED, test=True) if s.people == "test"]
    assert {s.dataset for s in test_sets} == {"ipn"} and len(test_sets) == 4  # Zenodo has no test split
    assert not any(s.people == "test" for s in standard_sets(MIXED))


def test_sets_are_seeded_by_name_and_all_way(tiny_data, tiny_zenodo):
    pool = RecordingPool(MIXED, data_dirs={"ipn": tiny_data, "zenodo": tiny_zenodo})
    ipn = by_name(MIXED, "val/ipn/heldout/different", episodes=5)
    first, again = sample_episodes(ipn, MIXED, pool), sample_episodes(ipn, MIXED, pool)
    assert sources(first) == sources(again)
    assert sources(sample_episodes(dataclasses.replace(ipn, name="other"), MIXED, pool)) != sources(first)
    assert all(set(e.gestures) == {"TUP", "TDN", "TLT", "TRT", "OP2"} for e in first)  # all-way, held-out
    for e in first:  # cross-person queries
        assert all(s.video[:4] != q.video[:4] for s, q in zip(e.support_sources, e.query_sources))
    zenodo = sample_episodes(by_name(MIXED, "val/zenodo/heldout/same", episodes=5), MIXED, pool)
    assert all(set(e.gestures) == {"Z09", "Z10", "Z12"} for e in zenodo)
    assert all(b.video.startswith("S") for e in zenodo for b in e.background_sources)  # IPN background


def test_fit_set_mirrors_training(tiny_data, tiny_zenodo):
    pool = RecordingPool(MIXED, data_dirs={"ipn": tiny_data, "zenodo": tiny_zenodo})
    episodes = sample_episodes(by_name(MIXED, "fit", episodes=40), MIXED, pool)
    assert all(len(e.gestures) == MIXED.episode_gestures for e in episodes)
    datasets = [{dataset_of(g).name for g in e.gestures} for e in episodes]
    assert all(len(d) == 1 for d in datasets)  # one dataset per episode
    assert {next(iter(d)) for d in datasets} == {"ipn", "zenodo"}  # both appear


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
def tiny_run(tmp_path, tiny_data, tiny_zenodo):
    run = tmp_path / "run"
    ts = TrainSettings(steps=2, episodes_per_step=2, validate_every=1, validation_episodes=3)
    dirs = {"ipn": tiny_data, "zenodo": tiny_zenodo}
    train(MIXED, ts, run, data_dirs=dirs, device=torch.device("cpu"))
    return run, dirs


def test_evaluate_report_and_baseline_cache(tmp_path, tiny_run, monkeypatch):
    run, dirs = tiny_run
    kwargs = dict(data_dirs=dirs, cache_dir=tmp_path / "cache", device=torch.device("cpu"), episodes=4)
    out = evaluate_run(run, **kwargs)
    assert out == run / "eval" / "step_00002"
    rows = list(csv.DictReader(open(out / "predictions.csv")))
    names = [s.name for s in standard_sets(MIXED)]
    methods = {"encoder", "raw", "dtw", *(f"untrained_{s}" for s in evaluate.UNTRAINED_SEEDS)}
    assert {(r["set"], r["method"]) for r in rows} == {(n, m) for n in names for m in methods}
    sets = {r["set"]: r for r in csv.DictReader(open(out / "sets.csv"))}
    assert [sets[n]["way"] for n in ("val/ipn/trained/same", "val/zenodo/trained/same", "val/zenodo/heldout/same")] \
        == ["7", "9", "3"]

    before = (out / "predictions.csv").read_text()
    monkeypatch.setattr(evaluate, "dtw_distances", lambda episodes: pytest.fail("baseline cache missed"))
    evaluate_run(run, **kwargs)
    assert (out / "predictions.csv").read_text() == before

    report = report_run(run)
    summary = (report / "summary.md").read_text()
    assert all(f"`{n}`" in summary for n in names)
    assert (report / "curves.png").exists() and (report / "confusion_val_zenodo_heldout_different.png").exists()


def test_report_without_evaluation(tiny_run):
    run, _ = tiny_run
    assert (report_run(run) / "curves.png").exists()


def test_only_fit_sees_augmentation_and_synthetic_classes():
    settings = dataclasses.replace(MIXED, roll_degrees=(60.0,), drift_directions=2, augment_noise=0.01,
                                   augment_rotation_degrees=20.0)
    for s in standard_sets(settings, test=True):
        es = episode_settings(s, settings)
        kept = (es.roll_degrees, es.drift_directions, es.augment_noise, es.augment_rotation_degrees)
        assert kept == ((60.0,), 2, 0.01, 20.0) if s.name == "fit" else kept == ((), 0, 0.0, 0.0), s.name


def test_label_order_with_synthetic_variants():
    from gesture.encoder.report import label_order
    labels = ["C2F", "C1F+roll-60", "C1F+drift90", "C1F", "C1F+roll+60", "C1F+drift0", "Z05"]
    assert label_order(labels) == ["C1F", "C1F+drift0", "C1F+drift90", "C1F+roll-60", "C1F+roll+60", "C2F", "Z05"]
