import json

import numpy as np
import pytest

from gesture.encoder.evaluate import PREDICTION_FIELDS, write_csv
from gesture.encoder.tables import METHODS, selected_eval, table


def fake_run(run_dir, correct, how="selected", step=100):
    """An evaluation of one set ``s`` with 2 queries per episode; ``correct``: method -> per-episode
    number of correct queries (0-2)."""
    out = run_dir / "eval" / f"step_{step:05d}"
    rows = [{"set": "s", "method": m, "episode": e, "query": q, "true": f"G{q}",
             "predicted": f"G{q}" if q < n else "X", "own_distance": 0, "nearest_other": 0}
            for m, counts in correct.items() for e, n in enumerate(counts) for q in range(2)]
    write_csv(out / "predictions.csv", rows, PREDICTION_FIELDS)
    write_csv(out / "sets.csv", [{"set": "s", "way": 2, "distinct_pairs": 7}], ["set", "way", "distinct_pairs"])
    (out / "checkpoint.json").write_text(json.dumps({"step": step, "how": how}))
    return run_dir


def test_table_means_ranges_and_paired_gap(tmp_path):
    baselines = {"dtw": [1, 1, 1, 1], "raw": [0, 0, 0, 0]}
    runs = [fake_run(tmp_path / "a", {"encoder": [2, 2, 2, 2], **baselines}),
            fake_run(tmp_path / "b", {"encoder": [2, 2, 0, 0], **baselines})]
    (row,) = table(runs)
    assert (row["set"], row["runs"], row["distinct_pairs"]) == ("s", 2, "7")
    assert (row["encoder"], row["dtw"], row["raw"]) == (0.75, 0.5, 0.0)
    assert (row["encoder_run_min"], row["encoder_run_max"]) == (0.5, 1.0)
    assert row["encoder_low"] < 0.75 < row["encoder_high"]
    assert (row["dtw_low"], row["dtw_high"]) == (0.5, 0.5)  # every episode the same: no uncertainty
    assert row["encoder_minus_dtw"] == 0.25
    # paired: the gap's interval is the encoder's shifted by DTW's constant 0.5
    assert row["encoder_minus_dtw_low"] == pytest.approx(row["encoder_low"] - 0.5)
    assert set(METHODS) <= set(row)


def test_selected_eval_needs_exactly_one(tmp_path):
    run = fake_run(tmp_path / "r", {"encoder": [1]}, how="given", step=200)
    with pytest.raises(ValueError, match="found 0"):
        selected_eval(run)
    fake_run(run, {"encoder": [1]}, step=300)
    assert selected_eval(run).name == "step_00300"
    fake_run(run, {"encoder": [1]}, step=400)
    with pytest.raises(ValueError, match="found 2"):
        selected_eval(run)


def test_single_run(tmp_path):
    (row,) = table([fake_run(tmp_path / "a", {m: [2, 1] for m in METHODS})])
    assert row["encoder_run_min"] == row["encoder_run_max"] == 0.75
    assert np.isclose(row["encoder_minus_dtw"], 0)
