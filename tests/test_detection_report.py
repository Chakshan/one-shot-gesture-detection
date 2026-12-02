"""Reporting preserves evaluation slices, fixed thresholds and seed independence."""
import copy
import json
import math

import pytest

from gesture.detection_report import (METRICS, cell, digest, load_measurements,
                                      paired_splits, render_table, select, summarize)


def measurement(seed=0, method="encoder", split="test", **overrides):
    return {"id": f"conv_seed{seed}" if method == "encoder" else "dtw",
            "configuration": "conv_bg0" if method == "encoder" else "dtw",
            "architecture": "conv" if method == "encoder" else "dtw", "background_weight": 0,
            "negative_policy": "nog", "method": method, "seed": seed,
            "split": split, "policy": "budget_0.5", "group": "all", "condition": "pooled",
            **dict.fromkeys(METRICS, .5), **overrides}


def test_sample_sd_partial_completion_and_single_dtw():
    rows = [measurement(recall=.2), measurement(1, recall=.4), measurement(None, "dtw", recall=.1)]
    conv, dtw = summarize(rows, [0, 1, 2])
    assert conv["metrics"]["recall"]["mean"] == pytest.approx(.3)
    assert conv["metrics"]["recall"]["sd"] == pytest.approx(math.sqrt(.02))
    assert cell(conv, {"key": "n"}, {}) == "2/3"
    assert dtw["n"] == 1 and dtw["metrics"]["recall"]["sd"] is None
    assert cell(dtw, {"key": "n"}, {}) == "—"
    one = summarize(rows[:1], [0, 1, 2])[0]
    assert cell(one, {"key": "recall", "format": "percent", "decimals": 1}, {}) == "20.0"


@pytest.mark.parametrize("extra,message", [
    (measurement(), "duplicate training seed"),
    (measurement(1, condition="mixed"), "select one condition"),
    (measurement(1, policy="max_f1"), "select one policy"),
    (measurement(1, split="validation"), "select one split"),
    (measurement(1, group="5way"), "select one group"),
    (measurement(5), "unexpected seeds")])
def test_refuse_pseudoreplication_and_mixed_evaluation_slices(extra, message):
    with pytest.raises(ValueError, match=message):
        summarize([measurement(), extra], [0, 1, 2])


def test_comparing_splits_only_uses_same_completed_seeds():
    rows = [measurement(0, split="validation"), measurement(1, split="validation"), measurement(0)]
    paired = paired_splits(rows)
    assert len(paired) == 2 and {r["seed"] for r in paired} == {0}


def test_configurable_columns_and_precision_without_metric_changes(tmp_path):
    rows = [measurement(recall=.23456), measurement(1, recall=.33456)]
    summary = summarize(select(rows, {"split": "test", "condition": ["pooled"]}), [0, 1, 2])
    spec = {"name": "test", "title": "Custom", "columns": [
        {"key": "recall", "label": "Recall %", "format": "percent", "decimals": 2},
        {"key": "architecture", "label": "Model", "format": "text"}]}
    original = copy.deepcopy(summary)
    render_table(tmp_path, spec, summary, {"architecture": {"conv": "Convolution"}})
    assert (tmp_path / "test.csv").read_text().splitlines() == ["Recall %,Model", "28.46 ± 7.07,Convolution"]
    assert r"Recall \%" in (tmp_path / "test.tex").read_text()
    assert summary == original


def test_undefined_timing_is_not_silently_averaged():
    result = summarize([measurement(), measurement(1, timing_median_s=None)], [0, 1, 2])[0]
    assert result["metrics"]["timing_median_s"] == {"mean": None, "sd": None, "n_valid": 1}


@pytest.fixture
def saved_results(tmp_path):
    def write(path, obj):
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(obj))
    record = {k: v for k, v in measurement().items() if k not in METRICS}
    for k in ("split", "policy", "group", "condition"):
        record.pop(k)
    record.update(validation_dir="validation", test_dir="test")
    aggregate = {k: v for k, v in measurement().items() if k in METRICS or k in ("method", "policy", "group", "condition")}
    summary = {m: {"budget_0.5": {"threshold": .5, "aggregates": [{**aggregate, "method": m}]}} for m in ("encoder", "dtw")}
    val = tmp_path / "validation"
    test = tmp_path / "test"
    write(val / "summary.json", summary)
    write(val / "config.json", {"cache_key": {"suite_sha256": "val-hash", "checkpoint_sha256": "checkpoint"}})
    cert = {"selected_on": "validation", "validation_config_sha256": digest(val / "config.json"),
            "validation_summary_sha256": digest(val / "summary.json"), "validation_suite_sha256": "val-hash",
            "checkpoint_sha256": "checkpoint", "methods": summary}
    write(test / "thresholds.json", cert)
    write(test / "summary.json", summary)
    write(test / "config.json", {"test_context": {"suite_sha256": "test-hash"}, "threshold_selection_on_test": False,
                                 "thresholds_sha256": digest(test / "thresholds.json"), "checkpoint_sha256": "checkpoint"})
    dtw = {**record, "id": "dtw", "configuration": "dtw", "architecture": "dtw", "method": "dtw", "seed": None}
    registry = {"suite_sha256": {"validation": "val-hash", "test": "test-hash"}, "runs": [record, dtw]}
    return registry, tmp_path, write


def test_loader_includes_one_reference_and_checks_thresholds(saved_results):
    registry, root, write = saved_results
    rows, pending = load_measurements(registry, root)
    assert len(rows) == 4 and not pending
    assert len([r for r in rows if r["method"] == "dtw" and r["split"] == "test"]) == 1
    summary = json.loads((root / "test/summary.json").read_text())
    summary["encoder"]["budget_0.5"]["threshold"] = .6
    write(root / "test/summary.json", summary)
    with pytest.raises(ValueError, match="test threshold differs"):
        load_measurements(registry, root)


def test_wrong_suite_and_modified_validation_are_rejected(saved_results):
    registry, root, write = saved_results
    wrong = copy.deepcopy(registry)
    wrong["suite_sha256"]["test"] = "other-suite"
    with pytest.raises(ValueError, match="wrong test suite"):
        load_measurements(wrong, root)
    config = json.loads((root / "validation/config.json").read_text())
    config["changed"] = True
    write(root / "validation/config.json", config)
    with pytest.raises(ValueError, match="certificate does not match"):
        load_measurements(registry, root)


def test_missing_artifacts_are_pending_but_duplicate_dtw_is_invalid(saved_results):
    registry, root, _ = saved_results
    (root / "test/summary.json").unlink()
    _, pending = load_measurements(registry, root)
    assert len(pending) == 2 and {r["split"] for r in pending} == {"test"}
    registry["runs"].append({**registry["runs"][-1], "id": "extra_dtw"})
    with pytest.raises(ValueError, match="exactly one"):
        load_measurements(registry, root)
