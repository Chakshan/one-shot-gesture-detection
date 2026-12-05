"""Score registered checkpoints on fixed, held-out ASL one-shot classification tasks.

CPU evaluation can run alongside GPU training. Test tasks never select checkpoints.
Use ``python -m gesture.encoder.classification --watch`` to include later completed runs.
"""
import argparse
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from gesture.config import ASL_DIR, IPN_DIR, REPO_ROOT
from gesture.data.audit import digest, json_text
from gesture.data.synthetic import Sources
from gesture.dtw import dtw_distance
from gesture.encoder.eval_sets import EvalSet
from gesture.encoder.evaluate import (prediction_rows,
                                      reference_settings, set_summary, write_csv, PREDICTION_FIELDS)
from gesture.encoder.train import load_checkpoint


def input_rules(settings):
    """The sampling/input rules shared across architectures; training augmentation is ignored."""
    names = ("window_headroom", "max_window_s", "min_support_presence", "min_recent_presence",
             "recent_window_s", "position", "asl_trim")
    return {**{k: getattr(settings, k) for k in names},
            "featurizer": type(settings.featurizer).__name__,
            "featurizer_settings": dataclasses.asdict(settings.featurizer)}


def check_settings(settings, manifest):
    train = set(settings.train_gestures)
    if (settings.asl_split != "signers" or settings.asl_trim is not None
            or not train <= set(manifest["asl"]["gestures"]["train"])
            or train & set(manifest["asl"]["gestures"]["test"])):
        raise ValueError("classification requires untrimmed ASL signer-split training with held-out test signs")
    if settings.featurizer != reference_settings(settings).featurizer:
        raise ValueError("this comparison requires the shared resampled input used by Conv, Dual-shape and DTW")


class TestPool:
    """EvalSet interface backed only by hash-verified, frozen test recordings."""
    __test__ = False

    def __init__(self, sources):
        self.sources = sources

    def get(self, dataset, subjects):
        manifest = self.sources.manifest
        if dataset != "asl" or set(subjects) != set(manifest["asl"]["subjects"]["test"]):
            raise ValueError("classification pool permits only the frozen ASL test subjects")
        return [self.sources.get("asl", v) for v in sorted(manifest["asl"]["recordings"]["test"])]


class Tasks:
    def __init__(self, sources, settings, spec):
        check_settings(settings, sources.manifest)
        self.rules = input_rules(settings)
        self.episodes = {}
        self.manifest = {"source_splits_sha256": digest(sources.protocol / "splits.json"),
                         "input_rules": self.rules, "tasks": {}}
        pool = TestPool(sources)
        subjects = tuple(sorted(sources.manifest["asl"]["subjects"]["test"]))
        gestures = tuple(sources.manifest["asl"]["gestures"]["test"])
        for way in spec["ways"]:
            definition = EvalSet(f"test/asl/{way}way", "asl", subjects, gestures, way)
            eps = definition.sample_episodes(pool, settings, spec["episodes"])
            self.episodes[way] = eps
            records = {r.video: r for r in pool.get("asl", subjects)}
            for ep in eps:
                if ep.background_sources or any(records[s.video].subject == records[q.video].subject
                                                for s, q in zip(ep.support_sources, ep.query_sources)):
                    raise ValueError("classification episodes must be cross-person and foreground-only")
            self.manifest["tasks"][str(way)] = {
                **dataclasses.asdict(definition), **set_summary(definition, eps),
                "episodes_manifest": [{"gestures": ep.gestures,
                                       "support": [s._asdict() for s in ep.support_sources],
                                       "query": [q._asdict() for q in ep.query_sources]} for ep in eps]}
        self.sha256 = hashlib.sha256(json_text(self.manifest).encode()).hexdigest()

    def check(self, settings):
        if input_rules(settings) != self.rules:
            raise ValueError("model changes classification windows or eligibility; a matched comparison needs identical inputs")


@torch.no_grad()
def encoder_task_distances(model, tasks, device):
    """Embed each distinct source window once; episode repetition must not repeat inference."""
    windows = {}
    for episodes in tasks.episodes.values():
        for episode in episodes:
            for part in ("support", "query"):
                for source, features, mask in zip(getattr(episode, part+"_sources"),
                                                  getattr(episode, part), getattr(episode, part+"_mask")):
                    if source not in windows:
                        windows[source] = (features, mask)
    sources = list(windows)
    positions = {s: i for i, s in enumerate(sources)}
    model.eval()
    representations = []
    for start in range(0, len(sources), 256):
        batch = [windows[s] for s in sources[start:start+256]]
        features = torch.from_numpy(np.stack([x for x, _ in batch])).to(device)
        masks = torch.from_numpy(np.stack([m for _, m in batch])).to(device)
        representations.append(model(features, masks).cpu())
    embeddings = torch.cat(representations)
    result = {}
    for way, episodes in tasks.episodes.items():
        support = embeddings[torch.tensor([[positions[s] for s in ep.support_sources] for ep in episodes])]
        query = embeddings[torch.tensor([[positions[q] for q in ep.query_sources] for ep in episodes])]
        result[way] = torch.cdist(query, support).numpy()
    print(f"Embedded {len(sources)} distinct windows once across all classification episodes", flush=True)
    return result


def dtw_task_distances(tasks):
    """Batch every needed query against each distinct support, reusing repeated pairs."""
    templates = {}
    for episodes in tasks.episodes.values():
        for ep in episodes:
            for source, template in zip(ep.support_sources, ep.support):
                _, queries = templates.setdefault(source, (template, {}))
                for query_source, query in zip(ep.query_sources, ep.query):
                    queries.setdefault(query_source, query)
    pairs = {}
    for source, (template, queries) in templates.items():
        keys = list(queries)
        distances = dtw_distance(np.stack([queries[q] for q in keys]), template)
        pairs.update({(q, source): float(d) for q, d in zip(keys, distances)})
    print(f"Scored {len(pairs)} distinct DTW window pairs once across all episodes", flush=True)
    return {way: np.array([[[pairs[q, s] for s in ep.support_sources] for q in ep.query_sources]
                           for ep in episodes]) for way, episodes in tasks.episodes.items()}


def score_tasks(tasks, method, model=None, device=torch.device("cpu")):
    """Full per-query predictions, with bounded inference batches to coexist with training."""
    predictions, results = [], {}
    encoded = encoder_task_distances(model, tasks, device) if method == "encoder" else None
    warped = dtw_task_distances(tasks) if method == "dtw" else None
    for way, episodes in tasks.episodes.items():
        print(f"Scoring {method}: {way}-way ({len(episodes)} episodes)", flush=True)
        if method == "encoder":
            distances = encoded[way]
        elif method == "dtw":
            distances = warped[way]
        else:
            raise ValueError(f"unknown classification method: {method}")
        rows = list(prediction_rows(f"test/asl/{way}way", method, episodes, distances))
        # Classification always chooses a support. There is no rejection threshold.
        correct = sum(r["true"] == r["predicted"] for r in rows)
        results[str(way)] = {"accuracy": correct/len(rows), "correct": correct, "queries": len(rows),
                             "episodes": len(episodes),
                             "distinct_pairs": tasks.manifest["tasks"][str(way)]["distinct_pairs"]}
        predictions.extend(rows)
    return predictions, results


def save_result(directory, metadata, tasks, code_hashes, predictions, metrics):
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists():
        raise FileExistsError(directory)
    with tempfile.TemporaryDirectory(dir=directory.parent, prefix=".classification-") as temporary:
        stage = Path(temporary)
        write_csv(stage / "predictions.csv", predictions, PREDICTION_FIELDS)
        result = {**metadata, "tasks_sha256": tasks.sha256, "code_sha256": code_hashes,
                  "predictions_sha256": digest(stage / "predictions.csv"), "tasks": metrics}
        (stage / "summary.json").write_text(json_text(result))
        stage.rename(directory)
    return result


def evaluate_available(registry, sources, spec, out, state, root=REPO_ROOT):
    """Only frozen, completed checkpoints are eligible; never inspect test accuracy to pick one."""
    from gesture.detection_report import read

    done = []
    for run in registry["runs"]:
        if run["method"] != "encoder" or not run.get("test_dir"):
            # Mixed-negative ablations have validation records but no detection test certificate.
            ready = run.get("validation_dir") if run["method"] == "encoder" else None
            if ready is None:
                continue
            validation = root / ready
            if not (validation / "config.json").exists():
                continue
            val_config = read(validation / "config.json")
            step, checkpoint_hash = val_config["checkpoint_step"], val_config["cache_key"]["checkpoint_sha256"]
        else:
            test_dir = root / run["test_dir"]
            if not (test_dir / "summary.json").exists():
                continue
            certificate = read(test_dir / "thresholds.json")
            validation = root / run["validation_dir"]
            if (certificate["selected_on"] != "validation"
                    or certificate["validation_config_sha256"] != digest(validation / "config.json")
                    or certificate["validation_summary_sha256"] != digest(validation / "summary.json")):
                raise ValueError(f"{run['id']}: checkpoint does not match frozen validation selection")
            step, checkpoint_hash = certificate["checkpoint_step"], certificate["checkpoint_sha256"]
        checkpoint = root / run["training_dir"] / f"step_{step:05d}.pt"
        metadata = {k: v for k, v in run.items() if not k.endswith("_dir")}
        metadata.update(checkpoint_step=step, checkpoint_sha256=checkpoint_hash,
                        checkpoint_selection="frozen validation-selected checkpoint; no test selection")
        directory = out / "evaluations" / run["id"]
        if directory.exists():
            previous = read(directory / "summary.json")
            if (previous["checkpoint_sha256"] != checkpoint_hash
                    or previous["code_sha256"] != state["code_hashes"]
                    or previous["tasks_sha256"] != digest(out / "tasks.json")
                    or previous["predictions_sha256"] != digest(directory / "predictions.csv")):
                raise ValueError(f"{run['id']}: saved classification evaluation has changed")
            done.append(run["id"])
            continue
        if digest(checkpoint) != checkpoint_hash:
            raise ValueError(f"{run['id']}: checkpoint differs from recorded validation hash")
        if state.get("on_model"):
            state["on_model"](run["id"])
        print(f"Evaluating {run['id']}, validation-selected step {step}", flush=True)
        model, settings = load_checkpoint(checkpoint, torch.device("cpu"))
        check_settings(settings, sources.manifest)
        if "tasks" not in state:
            tasks = state["tasks"] = Tasks(sources, settings, spec)
            path = out / "tasks.json"
            if path.exists() and digest(path) != tasks.sha256:
                raise ValueError("saved classification episodes differ from current source/rules")
            path.write_text(json_text(tasks.manifest))
        tasks = state["tasks"]
        tasks.check(settings)
        baseline_dir = out / "evaluations/dtw"
        if not baseline_dir.exists():
            baseline = next(r for r in registry["runs"] if r["method"] == "dtw")
            predictions, metrics = score_tasks(tasks, "dtw")
            save_result(baseline_dir, {k: v for k, v in baseline.items() if not k.endswith("_dir")},
                        tasks, state["code_hashes"], predictions, metrics)
        predictions, metrics = score_tasks(tasks, "encoder", model)
        save_result(directory, metadata, tasks, state["code_hashes"], predictions, metrics)
        done.append(run["id"])
        if state.get("after_result"):
            state["after_result"]()
    return done


def main():
    from gesture.classification_report import build
    from gesture.detection_report import atomic_write, read

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--registry", type=Path, default=REPO_ROOT/"benchmarks/asl_detection/runs.json")
    parser.add_argument("--spec", type=Path, default=REPO_ROOT/"benchmarks/asl_classification/experiment.json")
    parser.add_argument("--config", type=Path, default=REPO_ROOT/"reports/asl_classification.json")
    parser.add_argument("--out", type=Path, default=REPO_ROOT/"runs/asl_classification")
    args = parser.parse_args()
    torch.set_num_threads(2)
    try:
        os.nice(10)
    except PermissionError:
        pass  # Some sandboxes forbid priority changes; the two-thread CPU limit still applies.
    registry, spec = read(args.registry), read(args.spec)
    if spec["episodes"] < 1 or spec["ways"] != [5, 10, 20]:
        raise ValueError("expected positive episode count and standard 5/10/20-way tasks")
    sources = Sources(REPO_ROOT/spec["source_splits"], {"asl": ASL_DIR, "ipn": IPN_DIR}, split="test")
    if digest(sources.protocol / "splits.json") != spec["source_splits_sha256"]:
        raise ValueError("classification source split changed")
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out/"experiment.json").exists() and read(args.out/"experiment.json") != spec:
        raise ValueError("classification specification changed; use a separate output")
    (args.out/"experiment.json").write_text(json_text(spec))
    files = ["encoder/classification.py", "encoder/eval_sets.py", "encoder/sampler.py", "encoder/evaluate.py",
             "encoder/train.py", "encoder/inputs.py", "encoder/settings.py", "data/features.py", "dtw.py",
             "encoder/models/conv.py", "encoder/models/dual_shape.py", "encoder/models/blocks.py"]
    state = {"code_hashes": {p: digest(Path(__file__).parents[1]/p) for p in files}}
    state["after_result"] = lambda: build(args.registry, args.config, args.out)
    state["on_model"] = lambda name: atomic_write(args.out/"status.json", json_text({
        "pid": os.getpid(), "status": "evaluating", "current_model": name, "device": "cpu"}))
    try:
        while True:
            done = evaluate_available(registry, sources, spec, args.out, state)
            batch = read(REPO_ROOT / registry["batch_status"])
            finished = batch["status"] in ("complete", "failed", "stopped")
            all_done = len(done) == sum(r["method"] == "encoder" for r in registry["runs"])
            status = {"pid": os.getpid(), "status": ("complete" if all_done else "incomplete") if finished else "waiting_for_models",
                      "completed": done, "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            atomic_write(args.out/"status.json", json_text(status))
            build(args.registry, args.config, args.out)
            if not args.watch or finished:
                break
            time.sleep(30)
    except BaseException as exc:
        atomic_write(args.out/"status.json", json_text({"pid": os.getpid(), "status": "failed", "error": str(exc)}))
        raise


if __name__ == "__main__":
    main()
