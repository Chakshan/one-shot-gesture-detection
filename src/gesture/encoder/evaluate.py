"""Score a checkpoint and the baselines on every standard episode set; write one row per query.

Run ``uv run python -m gesture.encoder.evaluate <run> [--step N] [--test]`` (default: the last
checkpoint; ``--test`` adds the test-subject sets). Output goes to ``runs/<run>/eval/step_N/``:

- ``predictions.csv``: per set, method, episode and query: the true and predicted gesture, the
  distance to its own support and to the nearest other support.
- ``sets.csv``: per set: people, gestures, query rule, way, episodes and distinct support-query
  pairs (episodes reuse instances, so pairs, not queries, bound how much a number can be trusted).

Methods: ``encoder`` (the checkpoint) and the baselines, scored on the same episodes: ``raw``
(squared differences frame by frame: how easy the set is), ``dtw`` (`gesture.dtw.dtw_distance` on
the same windows: the method to beat) and ``untrained_<seed>`` (the architecture with random
weights, 5 seeds: what it gives for free; their spread is the initialization noise). Baselines
depend only on the set and the sampler (and, for untrained, the architecture) settings, so they
are cached in ``runs/_baselines/``; delete it if the data changes. `gesture.encoder.report` turns
these files into tables and plots.
"""

import argparse
import csv
import dataclasses
import hashlib
import json
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import numpy as np
import torch

from gesture.config import DATA_DIR
from gesture.data.recording import Source
from gesture.dtw import dtw_distance
from gesture.encoder.eval_sets import EvalSet, episode_settings, people_recordings, sample_episodes, standard_sets
from gesture.encoder.models import build_model
from gesture.encoder.sampler import Episode
from gesture.encoder.settings import EncoderSettings
from gesture.encoder.train import RUNS_DIR, default_device, embed, load_checkpoint, to_tensors

UNTRAINED_SEEDS = range(5)
BATCH_EPISODES = 256
PREDICTION_FIELDS = ["set", "method", "episode", "query", "true", "predicted", "own_distance", "nearest_other"]


def raw_distances(episodes: Sequence[Episode]) -> np.ndarray:
    """``[E, N, N]`` (query x support) sums of squared feature differences, frame by frame."""
    return np.stack([((e.query[:, None] - e.support[None]) ** 2).sum((2, 3)) for e in episodes])


def dtw_distances(episodes: Sequence[Episode]) -> np.ndarray:
    """``[E, N, N]`` normalized DTW distances between query and support windows."""
    return np.stack([np.stack([dtw_distance(e.query, s) for s in e.support], 1) for e in episodes])


@torch.no_grad()
def encoder_distances(model: torch.nn.Module, episodes: Sequence[Episode], device: torch.device) -> np.ndarray:
    """``[E, N, N]`` Euclidean distances between query and support embeddings."""
    model.eval()
    out = []
    for i in range(0, len(episodes), BATCH_EPISODES):
        support, query, _ = embed(model, to_tensors(episodes[i:i + BATCH_EPISODES], device))
        out.append(torch.cdist(query, support).cpu().numpy())
    return np.concatenate(out)


def prediction_rows(set_name: str, method: str, episodes: Sequence[Episode], distances: np.ndarray) -> Iterator[dict]:
    """One row per query: nearest support wins; ties go to the lower index (``argmin``)."""
    own = np.eye(distances.shape[1], dtype=bool)
    others = np.where(own, np.inf, distances).min(-1)
    for e, (ep, d) in enumerate(zip(episodes, distances)):
        predicted = d.argmin(1)
        for i, code in enumerate(ep.gestures):
            yield {"set": set_name, "method": method, "episode": e, "query": i, "true": code,
                   "predicted": ep.gestures[predicted[i]], "own_distance": float(d[i, i]),
                   "nearest_other": float(others[e, i])}


def _key(*parts) -> str:
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _cached(path: Path, compute: Callable[[], list[dict]]) -> list[dict]:
    if path.exists():
        with path.open(newline="") as f:
            return list(csv.DictReader(f))
    rows = compute()
    write_csv(path, rows, PREDICTION_FIELDS)
    return rows


def baseline_rows(eval_set: EvalSet, settings: EncoderSettings, episodes: Sequence[Episode], source: Source,
                  cache_dir: Path, device: torch.device) -> list[dict]:
    """Rows of every baseline on ``episodes`` (``eval_set``'s), computed once per definition."""
    sampler = dataclasses.asdict(dataclasses.replace(episode_settings(eval_set, settings), model=None))
    data_key = _key(dataclasses.asdict(eval_set), sampler, source)
    model_key = _key(data_key, dataclasses.asdict(settings.model), type(settings.model).__name__)
    slug = eval_set.name.replace("/", "_")

    def rows(method, distances):
        return list(prediction_rows(eval_set.name, method, episodes, distances))

    def untrained():
        out = []
        for seed in UNTRAINED_SEEDS:
            torch.manual_seed(seed)
            model = build_model(settings.model).to(device)
            out += rows(f"untrained_{seed}", encoder_distances(model, episodes, device))
        return out

    return (_cached(cache_dir / f"{slug}-{data_key}-raw.csv", lambda: rows("raw", raw_distances(episodes)))
            + _cached(cache_dir / f"{slug}-{data_key}-dtw.csv", lambda: rows("dtw", dtw_distances(episodes)))
            + _cached(cache_dir / f"{slug}-{model_key}-untrained.csv", untrained))


def set_summary(eval_set: EvalSet, episodes: Sequence[Episode]) -> dict:
    pairs = {(s, q) for e in episodes for s, q in zip(e.support_sources, e.query_sources)}
    return {"set": eval_set.name, "people": eval_set.people, "gestures": eval_set.gestures,
            "query_subject": eval_set.query_subject, "way": len(episodes[0].gestures), "episodes": len(episodes),
            "queries": sum(len(e.gestures) for e in episodes), "distinct_pairs": len(pairs)}


def write_csv(path: Path, rows: Sequence[dict], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)


def checkpoint_path(run_dir: Path, step: int | None = None) -> Path:
    """``run_dir``'s checkpoint at ``step``, or its last one."""
    if step is not None:
        return run_dir / f"step_{step:05d}.pt"
    checkpoints = sorted(run_dir.glob("step_*.pt"))
    if not checkpoints:
        raise FileNotFoundError(f"no checkpoints in {run_dir}")
    return checkpoints[-1]


def evaluate_run(run_dir: Path, step: int | None = None, test: bool = False, source: Source = "raw",
                 data_dir: Path = DATA_DIR, cache_dir: Path = RUNS_DIR / "_baselines",
                 device: torch.device | None = None, episodes: int | None = None) -> Path:
    """Write ``predictions.csv`` and ``sets.csv`` for one checkpoint; returns their directory.
    ``episodes`` overrides every set's episode count (for quick looks and tests)."""
    device = device or default_device()
    checkpoint = checkpoint_path(run_dir, step)
    model, settings = load_checkpoint(checkpoint, device)
    predictions, summaries, recordings = [], [], {}
    for eval_set in standard_sets(settings, test):
        if episodes is not None:
            eval_set = dataclasses.replace(eval_set, episodes=episodes)
        if eval_set.people not in recordings:
            recordings[eval_set.people] = people_recordings(eval_set.people, settings, source, data_dir)
        eps = sample_episodes(eval_set, settings, recordings[eval_set.people])
        predictions += prediction_rows(eval_set.name, "encoder", eps, encoder_distances(model, eps, device))
        predictions += baseline_rows(eval_set, settings, eps, source, cache_dir, device)
        summaries.append(set_summary(eval_set, eps))
        print(f"{eval_set.name}: {summaries[-1]['distinct_pairs']} distinct pairs", flush=True)
    out = run_dir / "eval" / checkpoint.stem
    write_csv(out / "predictions.csv", predictions, PREDICTION_FIELDS)
    write_csv(out / "sets.csv", summaries, list(summaries[0]))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", help="run name (runs/<run>/)")
    parser.add_argument("--step", type=int, help="checkpoint step (default: the last)")
    parser.add_argument("--test", action="store_true", help="also score the test-subject sets")
    args = parser.parse_args()
    print(evaluate_run(RUNS_DIR / args.run, args.step, args.test))


if __name__ == "__main__":
    main()
