"""Score a checkpoint and the baselines on every standard episode set; write one row per query.

Run ``uv run python -m gesture.encoder.evaluate <run> [--step N] [--test]`` (default: the
selected checkpoint, `select_step`; ``--test`` adds the test and transfer sets). Sets: the run's ``fit`` sets and
`gesture.encoder.eval_sets.standard_sets`. Output goes to ``runs/<run>/eval/step_N/``:

- ``checkpoint.json``: which step was scored and how it was chosen (``selected`` or ``given``).
- ``predictions.csv``: per set, method, episode and query: the true and predicted gesture, the
  distance to its own support and to the nearest other support.
- ``sets.csv``: per set: dataset, number of subjects and gestures, way, episodes and distinct
  support-query pairs (episodes reuse instances, so pairs, not queries, bound how much a number can
  be trusted).

Methods: ``encoder`` (the checkpoint) and the baselines, scored on the same episodes (the same
support and query instances): ``raw`` (squared differences frame by frame: how easy the set is),
``dtw`` (`gesture.dtw.dtw_distance`: the method to beat), both always on the reference resampled
windows whatever the run's architecture reads (`reference_settings`), and ``untrained_<seed>``
(the run's architecture with random weights on the run's own windows, 5 seeds: what it gives for
free; their spread is the initialization noise). Baselines
depend only on the set and the sampler (and, for untrained, the architecture) settings, so they
are cached in ``runs/_baselines/``; delete it if the data changes. `gesture.encoder.report` turns
these files into tables and plots.
"""

import argparse
import csv
import dataclasses
import hashlib
import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path

import numpy as np
import torch

from gesture.data.recording import Source
from gesture.dtw import dtw_distance
from gesture.encoder.eval_sets import EvalSet, episode_settings, fit_sets, standard_sets
from gesture.encoder.models import build_model
from gesture.encoder.models.conv import ConvSettings
from gesture.encoder.sampler import Episode, RecordingPool
from gesture.encoder.settings import EncoderSettings
from gesture.encoder.splits import split_of
from gesture.encoder.train import RUNS_DIR, default_device, embed, load_checkpoint, to_tensors

UNTRAINED_SEEDS = range(5)
SELECTION_COLUMN = "val_asl_20way_accuracy"
SELECTION_WINDOW = 3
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


def reference_settings(settings: EncoderSettings) -> EncoderSettings:
    """``settings`` with the reference input windows (`gesture.encoder.inputs.ResampledWindows`):
    what the raw and DTW baselines are always scored on, whatever the run's architecture reads, so
    every run is compared with the same baseline numbers. Only the window features differ: episodes
    pick the same instances (the sampler's random draws do not depend on features)."""
    return dataclasses.replace(settings, model=ConvSettings())


def baseline_rows(eval_set: EvalSet, settings: EncoderSettings, episodes: Sequence[Episode],
                  reference_episodes: Sequence[Episode], source: Source, cache_dir: Path,
                  device: torch.device) -> list[dict]:
    """Rows of every baseline, computed once per definition: ``raw`` and ``dtw`` on
    ``reference_episodes`` (`reference_settings`), ``untrained_<seed>`` on the run's own ``episodes``
    (its architecture with random weights on its own inputs)."""
    if [(e.support_sources, e.query_sources) for e in episodes] != \
            [(e.support_sources, e.query_sources) for e in reference_episodes]:
        raise ValueError(f"{eval_set.name}: reference episodes picked different instances")
    sampler = dataclasses.asdict(dataclasses.replace(episode_settings(eval_set, settings), model=None))
    data_key = _key(dataclasses.asdict(eval_set), sampler, source)
    model_key = _key(data_key, dataclasses.asdict(settings.model), type(settings.model).__name__)
    slug = eval_set.name.replace("/", "_")

    def rows(method, distances, eps=episodes):
        return list(prediction_rows(eval_set.name, method, eps, distances))

    def untrained():
        out = []
        for seed in UNTRAINED_SEEDS:
            torch.manual_seed(seed)
            model = build_model(settings.model, settings.num_features).to(device)
            out += rows(f"untrained_{seed}", encoder_distances(model, episodes, device))
        return out

    ref = reference_episodes
    return (_cached(cache_dir / f"{slug}-{data_key}-raw.csv", lambda: rows("raw", raw_distances(ref), ref))
            + _cached(cache_dir / f"{slug}-{data_key}-dtw.csv", lambda: rows("dtw", dtw_distances(ref), ref))
            + _cached(cache_dir / f"{slug}-{model_key}-untrained.csv", untrained))


def set_summary(eval_set: EvalSet, episodes: Sequence[Episode]) -> dict:
    pairs = {(s, q) for e in episodes for s, q in zip(e.support_sources, e.query_sources)}
    return {"set": eval_set.name, "dataset": eval_set.dataset, "subjects": len(eval_set.subjects),
            "gestures": len(eval_set.gestures), "way": eval_set.ways, "episodes": len(episodes),
            "queries": sum(len(e.gestures) for e in episodes), "distinct_pairs": len(pairs)}


def write_csv(path: Path, rows: Sequence[dict], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)


def select_step(run_dir: Path) -> tuple[int, float]:
    """The checkpoint a run reports, and its smoothed score: the logged step with the highest
    ``SELECTION_COLUMN`` (``val/asl/20way`` accuracy) after averaging each step with its neighbours
    (``SELECTION_WINDOW`` checkpoints, fewer at the ends), earliest on ties. The smoothing keeps one
    lucky validation score from winning: ``val/asl/20way`` has only about 440 distinct support-query
    pairs (its 50 signs have 2-4 validation signers each)."""
    with (run_dir / "metrics.csv").open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get(SELECTION_COLUMN)]
    if not rows:
        raise ValueError(f"{run_dir}: no {SELECTION_COLUMN} in metrics.csv")
    scores = np.array([float(r[SELECTION_COLUMN]) for r in rows])
    half = SELECTION_WINDOW // 2
    smoothed = [scores[max(0, i - half):i + half + 1].mean() for i in range(len(scores))]
    best = int(np.argmax(smoothed))
    return int(rows[best]["step"]), float(smoothed[best])


def checkpoint_path(run_dir: Path, step: int | None = None) -> Path:
    """``run_dir``'s checkpoint at ``step``, or the selected one (`select_step`)."""
    return run_dir / f"step_{select_step(run_dir)[0] if step is None else step:05d}.pt"


def evaluate_run(run_dir: Path, step: int | None = None, test: bool = False, source: Source = "raw",
                 data_dirs: Mapping[str, Path] | None = None, cache_dir: Path = RUNS_DIR / "_baselines",
                 device: torch.device | None = None, episodes: int | None = None) -> Path:
    """Write ``checkpoint.json``, ``predictions.csv`` and ``sets.csv`` for one checkpoint (``step``,
    default the selected one); returns their directory.
    ``episodes`` overrides every set's episode count (for quick looks and tests)."""
    device = device or default_device()
    checkpoint = checkpoint_path(run_dir, step)
    model, settings = load_checkpoint(checkpoint, device)
    predictions, summaries = [], []
    pool = RecordingPool(settings, source, data_dirs)
    sets = fit_sets(settings, data_dirs) + standard_sets(data_dirs, test)
    split_of(settings).check(settings, sets, pool)
    for eval_set in sets:
        count = () if episodes is None else (episodes,)
        eps = eval_set.sample_episodes(pool, settings, *count)
        ref = eps if settings.featurizer == reference_settings(settings).featurizer else \
            eval_set.sample_episodes(pool, reference_settings(settings), *count)
        predictions += prediction_rows(eval_set.name, "encoder", eps, encoder_distances(model, eps, device))
        predictions += baseline_rows(eval_set, settings, eps, ref, source, cache_dir, device)
        summaries.append(set_summary(eval_set, eps))
        print(f"{eval_set.name}: {summaries[-1]['distinct_pairs']} distinct pairs", flush=True)
    out = run_dir / "eval" / checkpoint.stem
    write_csv(out / "predictions.csv", predictions, PREDICTION_FIELDS)
    write_csv(out / "sets.csv", summaries, list(summaries[0]))
    chosen = {"step": int(checkpoint.stem.split("_")[1]), "how": "given" if step is not None else "selected"}
    if step is None:
        chosen |= {"rule": f"max {SELECTION_COLUMN}, {SELECTION_WINDOW}-checkpoint moving average",
                   "smoothed_score": select_step(run_dir)[1]}
    (out / "checkpoint.json").write_text(json.dumps(chosen, indent=2))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", help="run name (runs/<run>/)")
    parser.add_argument("--step", type=int, help="checkpoint step (default: the selected one)")
    parser.add_argument("--test", action="store_true", help="also score the test and transfer sets")
    args = parser.parse_args()
    print(evaluate_run(RUNS_DIR / args.run, args.step, args.test))


if __name__ == "__main__":
    main()
