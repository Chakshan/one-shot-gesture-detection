"""Paper tables: accuracy per episode set and method, averaged over runs (seeds), with 95% bootstrap CIs.

Run ``uv run python -m gesture.encoder.tables <name> --runs asl_s0 asl_s1 asl_s2``; it reads each
run's selected evaluation (`selected_eval`) and writes ``runs/_tables/<name>/table.csv``, one row
per set: the encoder's, DTW's and raw's mean accuracy with a 95% interval, the encoder's range over
runs, encoder minus DTW with its interval, and the set's distinct support-query pairs.

Every run is scored on the same episodes (sets are seeded by name), so each set and method gives a
``[runs, episodes]`` matrix of per-episode accuracy (share of the episode's queries answered
correctly). Intervals resample whole episodes, because an episode's queries share its supports and
choices; each draw averages over runs, so the interval is that of the mean over seeds, and the
encoder's range over runs shows the seed spread separately. Encoder minus DTW is bootstrapped as
one difference matrix on the same draws (paired). Episodes reuse clips, so the intervals cover
episode sampling, not the choice of signers and signs: read them next to ``distinct_pairs``.
One run works too (the range is then a single value).
"""

import argparse
import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from gesture.encoder.evaluate import write_csv
from gesture.encoder.report import read_csv
from gesture.encoder.train import RUNS_DIR

RESAMPLES = 10_000
BOOTSTRAP_SEED = 0
METHODS = ("encoder", "dtw", "raw")


def selected_eval(run_dir: Path) -> Path:
    """``run_dir/eval/step_N/`` whose ``checkpoint.json`` says the step was selected (not given)."""
    found = [p.parent for p in sorted(run_dir.glob("eval/step_*/checkpoint.json"))
             if json.loads(p.read_text())["how"] == "selected"]
    if len(found) != 1:
        raise ValueError(f"{run_dir}: expected one evaluation of the selected checkpoint, found {len(found)}")
    return found[0]


def episode_accuracy(predictions: list[dict]) -> dict[tuple[str, str], np.ndarray]:
    """(set, method) -> ``[episodes]``: share of each episode's queries predicted correctly."""
    correct: dict[tuple[str, str], dict[int, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for r in predictions:
        correct[r["set"], r["method"]][int(r["episode"])].append(r["true"] == r["predicted"])
    return {k: np.array([np.mean(v[e]) for e in sorted(v)]) for k, v in correct.items()}


def load(run_dirs: Sequence[Path]) -> tuple[dict[tuple[str, str], np.ndarray], list[dict]]:
    """(set, method) -> ``[runs, episodes]`` for `METHODS`, and the first run's ``sets.csv`` rows."""
    evals = [selected_eval(d) for d in run_dirs]
    per_run = [episode_accuracy(read_csv(e / "predictions.csv")) for e in evals]
    sets = read_csv(evals[0] / "sets.csv")
    return {(s["set"], m): np.stack([acc[s["set"], m] for acc in per_run]) for s in sets for m in METHODS}, sets


def bootstrap(acc: np.ndarray) -> tuple[float, float]:
    """95% percentile interval of the mean over runs and episodes, resampling episodes."""
    episodes = acc.mean(0)
    idx = np.random.default_rng(BOOTSTRAP_SEED).integers(len(episodes), size=(RESAMPLES, len(episodes)))
    low, high = np.percentile(episodes[idx].mean(1), [2.5, 97.5])
    return float(low), float(high)


def table(run_dirs: Sequence[Path]) -> list[dict]:
    """One row per set (see module docstring)."""
    acc, sets = load(run_dirs)
    rows = []
    for s in sets:
        name = s["set"]
        row = {"set": name, "way": s["way"], "runs": len(run_dirs), "distinct_pairs": s["distinct_pairs"]}
        for m in METHODS:
            row[m], (row[f"{m}_low"], row[f"{m}_high"]) = acc[name, m].mean(), bootstrap(acc[name, m])
        by_run = acc[name, "encoder"].mean(1)
        row["encoder_run_min"], row["encoder_run_max"] = by_run.min(), by_run.max()
        gap = acc[name, "encoder"] - acc[name, "dtw"]
        row["encoder_minus_dtw"], (row["encoder_minus_dtw_low"], row["encoder_minus_dtw_high"]) = gap.mean(), bootstrap(gap)
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name", help="table name: output goes to runs/_tables/<name>/")
    parser.add_argument("--runs", nargs="+", required=True, help="run names (runs/<run>/), e.g. the seeds of one config")
    args = parser.parse_args()
    rows = table([RUNS_DIR / r for r in args.runs])
    path = RUNS_DIR / "_tables" / args.name / "table.csv"
    write_csv(path, rows, list(rows[0]))
    print(path)


if __name__ == "__main__":
    main()
