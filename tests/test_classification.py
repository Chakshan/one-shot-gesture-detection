"""Classification uses held-out, matched tasks and validation-selected checkpoints."""
import copy
import dataclasses
import json

import numpy as np
import pytest
import torch

from test_synthetic import frozen_example, sources
from gesture.classification_report import load_results, summarize
from gesture.data.audit import digest
from gesture.data.synthetic import Sources
from gesture.encoder.classification import Tasks, TestPool, check_settings, dtw_task_distances, encoder_task_distances, evaluate_available, score_tasks
from gesture.encoder.evaluate import dtw_distances, encoder_distances
from gesture.encoder.models import build_model
from gesture.encoder.models.conv import ConvSettings
from gesture.encoder.models.dual_shape import DualShapeSettings
from gesture.encoder.settings import EncoderSettings


@pytest.fixture
def classification_setup(frozen_example, tmp_path):
    protocol, dirs = frozen_example
    source = Sources(protocol, dirs, split="test")
    train_signs = tuple(source.manifest["asl"]["gestures"]["train"])
    settings = EncoderSettings(train_gestures=train_signs, model=ConvSettings(width=8, embedding_dim=8, dilations=(1,)))
    run = tmp_path/"training"
    run.mkdir()
    checkpoint = run/"step_00000.pt"
    torch.save({"settings": dataclasses.asdict(settings), "model_type": "ConvSettings",
                "model": build_model(settings.model).state_dict(), "step": 0}, checkpoint)
    validation = tmp_path/"validation"
    validation.mkdir()
    (validation/"config.json").write_text(json.dumps({"checkpoint_step": 0,
        "cache_key": {"checkpoint_sha256": digest(checkpoint)}}))
    encoder = {"id": "conv_mixed_seed0", "configuration": "conv_mixed", "architecture": "conv",
               "background_weight": .3, "negative_policy": "mixed", "seed": 0, "method": "encoder",
               "cohort": "ablation", "study": "ablation", "training_dir": "training",
               "validation_dir": "validation", "test_dir": None}
    dtw = {**encoder, "id": "dtw", "configuration": "dtw", "architecture": "dtw", "method": "dtw", "seed": None,
           "cohort": "main", "background_weight": None, "negative_policy": "none", "training_dir": None}
    registry = {"runs": [encoder, dtw]}
    return source, settings, registry, tmp_path


def test_tasks_match_across_architectures_and_only_use_test_people(classification_setup):
    source, settings, _, _ = classification_setup
    first = Tasks(source, settings, {"ways": [5], "episodes": 3})
    dual = dataclasses.replace(settings, model=DualShapeSettings())
    other = Tasks(source, dual, {"ways": [5], "episodes": 3})
    assert first.sha256 == other.sha256
    people = {r.video: r.subject for r in TestPool(source).get("asl", source.manifest["asl"]["subjects"]["test"])}
    for ep, same in zip(first.episodes[5], other.episodes[5]):
        assert ep.support_sources == same.support_sources
        assert ep.query_sources == same.query_sources
        assert set(ep.gestures) <= set(source.manifest["asl"]["gestures"]["test"])
        assert all(people[s.video] != people[q.video] for s, q in zip(ep.support_sources, ep.query_sources))
        np.testing.assert_array_equal(ep.query, same.query)
    with pytest.raises(ValueError, match="only the frozen ASL test"):
        TestPool(source).get("asl", source.manifest["asl"]["subjects"]["train"])
    with pytest.raises(ValueError, match="identical inputs"):
        first.check(dataclasses.replace(settings, window_headroom=1.5))
    with pytest.raises(ValueError, match="held-out test signs"):
        check_settings(dataclasses.replace(settings, train_gestures=tuple(source.manifest["asl"]["gestures"]["test"])), source.manifest)


def test_classification_is_top_one_without_thresholds(classification_setup, monkeypatch):
    source, settings, _, _ = classification_setup
    tasks = Tasks(source, settings, {"ways": [5], "episodes": 2})
    import gesture.encoder.classification as mod
    # All distances are large: a detection threshold would reject these. Nearest support still wins.
    monkeypatch.setattr(mod, "encoder_task_distances", lambda model, tasks, device:
                        {5: np.tile(100+1-np.eye(5), (len(tasks.episodes[5]), 1, 1))})
    rows, result = score_tasks(tasks, "encoder")
    assert result["5"]["accuracy"] == 1 and result["5"]["correct"] == result["5"]["queries"] == 10
    assert len(rows) == 10


def test_unique_window_embedding_matches_standard_episode_evaluation(classification_setup):
    source, settings, _, _ = classification_setup
    tasks = Tasks(source, settings, {"ways": [5], "episodes": 3})
    model = build_model(settings.model)
    reused = encoder_task_distances(model, tasks, torch.device("cpu"))[5]
    original = encoder_distances(model, tasks.episodes[5], torch.device("cpu"))
    np.testing.assert_allclose(reused, original, atol=1e-6)
    np.testing.assert_array_equal(reused.argmin(-1), original.argmin(-1))


def test_batched_dtw_matches_standard_episode_evaluation(classification_setup):
    source, settings, _, _ = classification_setup
    tasks = Tasks(source, settings, {"ways": [5], "episodes": 3})
    batched = dtw_task_distances(tasks)[5]
    original = dtw_distances(tasks.episodes[5])
    np.testing.assert_allclose(batched, original, atol=1e-6)
    np.testing.assert_array_equal(batched.argmin(-1), original.argmin(-1))


def test_saved_results_resume_without_inference_and_detect_corruption(classification_setup, monkeypatch):
    source, _, registry, root = classification_setup
    out = root/"classification"
    out.mkdir()
    state = {"code_hashes": {"test": "frozen"}}
    done = evaluate_available(registry, source, {"ways": [5], "episodes": 2}, out, state, root)
    assert done == ["conv_mixed_seed0"]
    records, pending = load_results(registry, out)
    assert len(records) == 2 and not pending
    for r in records:
        assert 0 <= r["tasks"]["5"]["accuracy"] <= 1
    import gesture.encoder.classification as mod
    monkeypatch.setattr(mod, "score_tasks", lambda *a, **k: pytest.fail("recomputed saved test inference"))
    assert evaluate_available(registry, source, {"ways": [5], "episodes": 2}, out, state, root) == done
    (out/"evaluations/conv_mixed_seed0/predictions.csv").write_text("modified")
    with pytest.raises(ValueError, match="evaluation has changed"):
        evaluate_available(registry, source, {"ways": [5], "episodes": 2}, out, state, root)


def test_frozen_checkpoint_validation_is_checked_before_scoring(classification_setup):
    source, _, registry, root = classification_setup
    validation = root/"validation"
    (validation/"summary.json").write_text("{}")
    test = root/"test"
    test.mkdir()
    (test/"summary.json").write_text("{}")
    certificate = {"selected_on": "test", "checkpoint_step": 0, "checkpoint_sha256": "unused"}
    (test/"thresholds.json").write_text(json.dumps(certificate))
    registry["runs"][0]["test_dir"] = "test"
    with pytest.raises(ValueError, match="frozen validation selection"):
        evaluate_available(registry, source, {"ways": [5], "episodes": 2}, root/"out", {"code_hashes": {}}, root)


def test_seed_summary_keeps_dtw_independent_and_reports_sample_sd():
    base = {"id": "a", "configuration": "conv_bg0", "architecture": "conv", "method": "encoder", "seed": 0,
            "background_weight": 0., "negative_policy": "nog", "tasks_sha256": "same", "cohort": "main",
            "tasks": {"5": {"accuracy": .8}}}
    other = {**base, "id": "b", "seed": 1, "tasks": {"5": {"accuracy": 1.}}}
    dtw = {**base, "id": "dtw", "configuration": "dtw", "architecture": "dtw", "method": "dtw", "seed": None}
    conv, baseline = summarize([base, other, dtw])
    assert conv["metrics"]["accuracy_5way"]["mean"] == .9
    assert conv["metrics"]["accuracy_5way"]["sd"] == pytest.approx(.2/np.sqrt(2))
    assert conv["n"] == 2 and conv["expected_n"] == 3
    assert baseline["n"] == 1 and baseline["metrics"]["accuracy_5way"]["sd"] is None
    with pytest.raises(ValueError, match="duplicate classification seed"):
        summarize([base, copy.deepcopy(base)])
    with pytest.raises(ValueError, match="different tasks_sha256"):
        summarize([base, {**other, "tasks_sha256": "different"}])
