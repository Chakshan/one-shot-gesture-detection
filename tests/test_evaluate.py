import csv
import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from conftest import ASL_ONLY, ASL_TRAIN, MIXED

from gesture.encoder import evaluate
from gesture.encoder.eval_sets import check_unseen, episode_settings, fit_sets, logged_sets, standard_sets
from gesture.encoder.evaluate import evaluate_run, prediction_rows, raw_distances, select_step
from gesture.encoder.presets import PRESETS
from gesture.encoder.report import report_run
from gesture.encoder.sampler import RecordingPool
from gesture.encoder.settings import NO_AUGMENTATION, augmentation
from gesture.encoder.train import TrainSettings, train


def sources(episodes):
    return [(e.support_sources, e.query_sources) for e in episodes]


def test_standard_sets_are_explicit(tiny_dirs):
    (val,) = standard_sets(tiny_dirs)
    assert (val.name, val.dataset, val.subjects, val.gestures, val.ways) == (
        "val/asl/20way", "asl", ("A_P3", "A_P4"), PRESETS["asl_val"], 20)  # the val split's signers
    sets = {s.name: s for s in standard_sets(tiny_dirs, test=True)}
    assert list(sets) == ["val/asl/20way", "test/asl/5way", "test/asl/10way", "test/asl/20way",
                          "transfer/zenodo/5way", "transfer/zenodo/10way", "transfer/zenodo/20way",
                          "transfer/ipn/5way", "transfer/ipn/10way"]
    assert sets["test/asl/5way"].subjects == ("A_P5", "A_P6") and sets["test/asl/5way"].gestures == PRESETS["asl_test"]
    assert sets["transfer/ipn/5way"].subjects == ("S0", "S1", "S2", "S3")  # every subject, both splits
    assert sets["transfer/ipn/5way"].gestures == PRESETS["ipn12"]


def test_fit_and_logged_sets(tiny_dirs):
    (fit,) = fit_sets(ASL_ONLY, tiny_dirs)
    assert (fit.name, fit.subjects, fit.gestures, fit.ways) == ("fit/asl", ("A_P0", "A_P1", "A_P2"), ASL_TRAIN, 5)
    assert fit.query_subject == ASL_ONLY.query_subject == "any"  # copies the training rule
    assert all(s.query_subject == "different" for s in standard_sets(tiny_dirs, test=True))
    assert [s.name for s in logged_sets(MIXED, tiny_dirs)] == ["fit/ipn", "fit/asl", "val/asl/20way"]  # table order
    assert fit_sets(MIXED, tiny_dirs)[0].gestures == PRESETS["ipn12"]


def test_episodes_are_seeded_by_name_cross_person_and_without_background(tiny_dirs):
    pool = RecordingPool(ASL_ONLY, data_dirs=tiny_dirs)
    (val,) = standard_sets(tiny_dirs)
    first, again = val.sample_episodes(pool, ASL_ONLY, 5), val.sample_episodes(pool, ASL_ONLY, 5)
    assert sources(first) == sources(again)
    assert sources(dataclasses.replace(val, name="other").sample_episodes(pool, ASL_ONLY, 5)) != sources(first)
    subject = {r.video: r.subject for r in pool.get("asl", val.subjects)}
    for e in first:
        assert len(set(e.gestures)) == 20 and set(e.gestures) <= set(PRESETS["asl_val"])
        assert all(subject[s.video] != subject[q.video] for s, q in zip(e.support_sources, e.query_sources))
        assert e.background.shape[0] == 0 and e.background_sources == ()


def test_no_evaluation_set_is_augmented(tiny_dirs):
    settings = dataclasses.replace(ASL_ONLY, **augmentation("all"))
    for s in fit_sets(settings, tiny_dirs) + standard_sets(tiny_dirs, test=True):
        es = episode_settings(s, settings)
        assert {k: getattr(es, k) for k in NO_AUGMENTATION} == NO_AUGMENTATION, s.name
    pool = RecordingPool(settings, data_dirs=tiny_dirs)
    (val,) = standard_sets(tiny_dirs)
    clean, trained_aug = val.sample_episodes(pool, ASL_ONLY, 5), val.sample_episodes(pool, settings, 5)
    for a, b in zip(clean, trained_aug):  # an augmented run answers exactly the same validation episodes
        np.testing.assert_array_equal(a.support, b.support)
        np.testing.assert_array_equal(a.query, b.query)


def test_check_unseen(tiny_dirs):
    sets = standard_sets(tiny_dirs, test=True)
    check_unseen(MIXED, sets)  # transfer sets may hold trained gestures (the reference encoder trains on IPN)
    for pool in ("asl_val", "asl_test"):
        with pytest.raises(ValueError, match="trains on"):
            check_unseen(dataclasses.replace(ASL_ONLY, train_gestures=ASL_TRAIN + PRESETS[pool][:1]), sets)


def test_select_step_prefers_a_plateau_to_a_spike(tmp_path):
    scores = [0.2, 0.9, 0.2, 0.6, 0.65, 0.6, 0.3]  # raw best is the spike at step 500
    with (tmp_path / "metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "val_asl_20way_accuracy"])
        writer.writerows((500 * i, x) for i, x in enumerate(scores))
    step, smoothed = select_step(tmp_path)
    assert step == 2000 and smoothed == pytest.approx((0.6 + 0.65 + 0.6) / 3)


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
def tiny_run(tmp_path, tiny_dirs):
    run = tmp_path / "run"
    ts = TrainSettings(steps=2, episodes_per_step=2, validate_every=1, validation_episodes=3)
    train(ASL_ONLY, ts, run, data_dirs=tiny_dirs, device=torch.device("cpu"))
    return run, tiny_dirs


def test_evaluate_report_and_baseline_cache(tmp_path, tiny_run, monkeypatch):
    run, dirs = tiny_run
    kwargs = dict(data_dirs=dirs, cache_dir=tmp_path / "cache", device=torch.device("cpu"), episodes=4, test=True)
    out = evaluate_run(run, **kwargs)
    assert out == run / "eval" / f"step_{select_step(run)[0]:05d}"
    assert json.loads((out / "checkpoint.json").read_text())["how"] == "selected"
    rows = list(csv.DictReader(open(out / "predictions.csv")))
    names = ["fit/asl"] + [s.name for s in standard_sets(dirs, test=True)]
    methods = {"encoder", "raw", "dtw", *(f"untrained_{s}" for s in evaluate.UNTRAINED_SEEDS)}
    assert {(r["set"], r["method"]) for r in rows} == {(n, m) for n in names for m in methods}
    sets = {r["set"]: r for r in csv.DictReader(open(out / "sets.csv"))}
    assert [sets[n]["way"] for n in ("fit/asl", "val/asl/20way", "test/asl/10way", "transfer/ipn/5way")] \
        == ["5", "20", "10", "5"]

    before = (out / "predictions.csv").read_text()
    monkeypatch.setattr(evaluate, "dtw_distances", lambda episodes: pytest.fail("baseline cache missed"))
    evaluate_run(run, **kwargs)
    assert (out / "predictions.csv").read_text() == before

    report = report_run(run)
    summary = (report / "summary.md").read_text()
    assert all(f"`{n}`" in summary for n in names)
    assert (report / "curves.png").exists() and (report / "confusion_val_asl_20way.png").exists()


def test_report_without_evaluation(tiny_run):
    run, _ = tiny_run
    assert (report_run(run) / "curves.png").exists()
