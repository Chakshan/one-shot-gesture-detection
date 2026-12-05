"""Train an encoder on episodes (`gesture.encoder.sampler`) with L_proto + lambda * L_bg.

Each step embeds ``episodes_per_step`` episodes in one forward pass (a speed trick only: losses
stay per episode, see `gesture.encoder.losses`), with AdamW and a cosine learning-rate decay.

Episodes come from a `gesture.encoder.sampler.MixedSampler` (one dataset per episode).

Every ``validate_every`` steps it saves a checkpoint and logs, on fixed episode sets
(`gesture.encoder.eval_sets.logged_sets`, independent of the training seed): ``fit/<dataset>``
(the training task, frozen, without augmentation, scored in eval mode, so unlike the ``train_*`` batch averages it is
comparable with validation) and ``val/asl/20way`` (unseen ASL signs on validation signers, which
picks the checkpoint). Columns are ``<set>_<score>`` with the set name's slashes as underscores
(``fit_asl_accuracy``, ``val_asl_20way_accuracy``); the set names are listed in ``settings.json``
under ``logged_sets``. Scores: the prototype loss and 1-shot accuracy (the query's nearest
prototype is its own); the background loss is logged only for training batches (``train_bg``),
since evaluation episodes have no background windows. Fuller scoring of checkpoints is
`gesture.encoder.evaluate`.

Run ``uv run python -m gesture.encoder.train <run> --gestures <preset> [--seed N] [--background-weight 0]
[--augment all] [--dataset-weights asl=0.65,jester=0.35] [--model dual_shape]`` (presets: `gesture.encoder.presets`; augmentations:
`gesture.encoder.settings.AUGMENTATIONS`, applied to training episodes only; architectures:
`gesture.encoder.models.ARCHITECTURES`, default ``conv``, each with its own input windows); output goes to ``runs/<run>/`` (``settings.json``, which
also records the git commit and whether tracked files had uncommitted changes, ``metrics.csv``,
``step_*.pt``).
"""

import argparse
import csv
import dataclasses
import json
import math
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from gesture.config import REPO_ROOT
from gesture.data.recording import Source
from gesture.encoder.eval_sets import logged_sets
from gesture.encoder.losses import background_loss, prototype_loss, squared_distances
from gesture.encoder.models import ARCHITECTURES, DEFAULT_ARCHITECTURE, build_model, settings_type
from gesture.encoder.models.conv import ConvSettings
from gesture.encoder.models.dual_shape import DualShapeSettings
from gesture.encoder.models.tcn import TCNSettings
from gesture.encoder.presets import gestures
from gesture.encoder.sampler import Episode, MixedSampler, RecordingPool
from gesture.encoder.settings import AUGMENTATIONS, EncoderSettings, augmentation
from gesture.encoder.splits import DEFAULT_SPLIT, SPLITS, split_of

RUNS_DIR = REPO_ROOT / "runs"


@dataclass(frozen=True)
class TrainSettings:
    """Attributes:
    temperature: gamma in L_proto.
    margin: m in L_bg (squared distance on unit vectors).
    background_weight: lambda; 0 trains with L_proto alone.
    episodes_per_step: Episodes per optimizer step.
    steps: Optimizer steps.
    learning_rate: AdamW peak learning rate (cosine decay to 0).
    weight_decay: AdamW weight decay.
    validate_every: Steps between validation points (each saves a checkpoint).
    validation_episodes: Episodes in each logged set (`gesture.encoder.eval_sets.logged_sets`).
    seed: Seed for model initialization and training episodes (logged sets are seeded by name).
    """

    temperature: float = 10.0
    margin: float = 1.0
    background_weight: float = 1.0
    episodes_per_step: int = 16
    steps: int = 30_000
    learning_rate: float = 1e-3
    weight_decay: float = 0.01
    validate_every: int = 500
    validation_episodes: int = 500
    seed: int = 0


def to_tensors(episodes: Sequence[Episode], device: torch.device) -> dict[str, torch.Tensor]:
    """Stack episodes: ``support``/``query`` ``[E, N, T, F]``, ``background`` ``[E, B, T, F]`` (+ masks)."""
    names = ("support", "support_mask", "query", "query_mask", "background", "background_mask")
    return {n: torch.from_numpy(np.stack([getattr(e, n) for e in episodes])).to(device) for n in names}


def embed(model: torch.nn.Module, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, ...]:
    """One forward pass over all windows -> support ``[E, N, D]``, query ``[E, N, D]``, background ``[E, B, D]``."""
    parts = ("support", "query", "background")
    shapes = [batch[p].shape[:2] for p in parts]
    feats = torch.cat([batch[p].flatten(0, 1) for p in parts])
    masks = torch.cat([batch[f"{p}_mask"].flatten(0, 1) for p in parts])
    z = model(feats, masks)
    sizes = [e * n for e, n in shapes]
    return tuple(chunk.reshape(*shape, z.shape[-1]) for chunk, shape in zip(torch.split(z, sizes), shapes))


@torch.no_grad()
def validate(model: torch.nn.Module, batch: dict[str, torch.Tensor], ts: TrainSettings) -> dict[str, float]:
    model.eval()
    support, query, _ = embed(model, batch)
    labels = torch.arange(support.shape[1], device=support.device)
    return {
        "proto": prototype_loss(support, query, ts.temperature).item(),
        "accuracy": (squared_distances(query, support).argmin(-1) == labels).float().mean().item(),
    }


def default_device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def _tuples(d: dict) -> dict:
    """JSON lists back to (nested) tuples, as the settings dataclasses store them."""
    def convert(v):
        return tuple(convert(x) for x in v) if isinstance(v, list) else v
    return {k: convert(v) for k, v in d.items()}


def load_checkpoint(path: Path, device: torch.device = torch.device("cpu")) -> tuple[torch.nn.Module, EncoderSettings]:
    """Model (in eval mode) and settings saved by `train`."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    s = dict(ckpt["settings"])
    if s.get("preprocessing", "legacy") != "legacy" or s.get("motion_preprocessing", False):
        raise ValueError("checkpoint requires archived experimental preprocessing; use its saved source snapshot")
    if s.pop("drift_episodes", 0):
        raise ValueError("checkpoint requires archived drift augmentation; use its saved source snapshot")
    for key in ("drift_signs", "drift_travel", "preprocessing", "preprocessing_fingerprint",
                "preprocessing_datasets", "motion_preprocessing", "motion_weights", "motion_min_track_presence",
                "motion_presence_scope", "motion_association", "motion_max_gap_s", "motion_min_train_presence",
                "motion_fingerprint"):
        s.pop(key, None)
    model_settings = settings_type(ckpt["model_type"])(**_tuples(s["model"]))
    settings = EncoderSettings(**_tuples({k: v for k, v in s.items() if k != "model"}), model=model_settings)
    model = build_model(settings.model, settings.num_features).to(device)
    model.load_state_dict(ckpt["model"])
    return model.eval(), settings


def git_state() -> dict:
    """The code a run was trained with: ``commit`` (None outside a git checkout) and ``dirty``
    (uncommitted changes to tracked files; untracked files are ignored)."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    try:
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": False}


def train(settings: EncoderSettings, ts: TrainSettings, run_dir: Path, source: Source = "raw",
          data_dirs: Mapping[str, Path] | None = None, device: torch.device | None = None,
          sampler_factory=None, run_metadata: dict | None = None) -> torch.nn.Module:
    """Train, validate and checkpoint into ``run_dir`` (must not exist). Returns the final model.

    ``data_dirs`` overrides dataset folders (`gesture.data.datasets.dataset_dir`).
    ``sampler_factory``, when supplied, receives ``(pool, training, settings, seed)``
    and returns an object with ``sample()``. Controlled experiments use this hook to
    enforce frozen source membership and choose negatives; other callers use MixedSampler.
    ``run_metadata`` adds experiment details to settings.json and every checkpoint.
    Progress is recorded after each successfully saved checkpoint in progress.json.
    """
    device = device or default_device()
    run_dir.mkdir(parents=True)
    logged = logged_sets(settings, data_dirs)
    config = {"settings": dataclasses.asdict(settings), "model_type": type(settings.model).__name__,
              "train_settings": dataclasses.asdict(ts), "logged_sets": [s.name for s in logged],
              "git": git_state()}
    if run_metadata is not None:
        config["experiment"] = run_metadata
    if config["git"]["dirty"]:
        print("warning: uncommitted changes to tracked files; settings.json records the commit as dirty")
    (run_dir / "settings.json").write_text(json.dumps(config, indent=2))

    torch.manual_seed(ts.seed)
    pool = RecordingPool(settings, source, data_dirs)
    split = split_of(settings)
    split.check(settings, logged, pool)
    training = split.training(pool)
    print("training recordings: " + ", ".join(f"{name} {len(recs)}" for name, recs in training.items()))
    if sampler_factory is None:
        sampler = MixedSampler(training, settings, ts.seed, pool.background())
    else:
        sampler = sampler_factory(pool, training, settings, ts.seed)
    if getattr(sampler, "provenance", None):
        config["sampler"] = sampler.provenance
        (run_dir / "settings.json").write_text(json.dumps(config, indent=2))
    batches = {s.name.replace("/", "_"): to_tensors(s.sample_episodes(pool, settings, ts.validation_episodes), device)
               for s in logged}

    model = build_model(settings.model, settings.num_features).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=ts.learning_rate, weight_decay=ts.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=ts.steps)

    scores = ("proto", "accuracy")
    fields = ["step", "train_proto", "train_bg", *(f"{p}_{s}" for p in batches for s in scores), "seconds"]
    with open(run_dir / "metrics.csv", "w", newline="") as f:
        csv.writer(f).writerow(fields)
    start, sums, count = time.time(), np.zeros(2), 0

    def checkpoint(step: int) -> None:
        nonlocal sums, count
        train_means = sums / count if count else np.full(2, np.nan)
        row = {"step": step, "train_proto": train_means[0], "train_bg": train_means[1],
               **{f"{p}_{k}": v for p, batch in batches.items() for k, v in validate(model, batch, ts).items()},
               "seconds": time.time() - start}
        # Step zero has no training batches yet, so its train_* means are intentionally NaN.
        validation_values = [v for k, v in row.items() if k not in ("train_proto", "train_bg")]
        if any(not math.isfinite(v) for v in validation_values):
            raise FloatingPointError("nonfinite validation score")
        with open(run_dir / "metrics.csv", "a", newline="") as f:
            csv.DictWriter(f, fields).writerow(row)
        print("  ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()))
        # Publish complete files so a status reader never sees a half-written checkpoint.
        path = run_dir / f"step_{step:05d}.pt"
        temporary = path.with_suffix(".tmp")
        torch.save({**config, "step": step, "model": model.state_dict()}, temporary)
        temporary.replace(path)
        progress = {"step": step, "total_steps": ts.steps, "seconds": row["seconds"],
                    "device": str(device), "validation_accuracy": row.get("val_asl_20way_accuracy")}
        temp_progress = run_dir / "progress.tmp"
        temp_progress.write_text(json.dumps(progress, indent=2))
        temp_progress.replace(run_dir / "progress.json")
        sums, count = np.zeros(2), 0

    checkpoint(0)
    for step in range(1, ts.steps + 1):
        model.train()
        support, query, background = embed(model, to_tensors([sampler.sample() for _ in range(ts.episodes_per_step)], device))
        proto = prototype_loss(support, query, ts.temperature)
        bg = background_loss(support, background, ts.margin)
        loss = proto + ts.background_weight * bg
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"nonfinite training loss at step {step}")
        optimizer.zero_grad()
        loss.backward()
        if step == 1 and any(p.grad is not None and not torch.isfinite(p.grad).all().item()
                             for p in model.parameters()):
            raise FloatingPointError("nonfinite first-step gradients")
        optimizer.step()
        schedule.step()
        sums += [proto.item(), bg.item()]
        count += 1
        if step % ts.validate_every == 0 or step == ts.steps:
            checkpoint(step)
    return model.eval()


SHARED_MODEL_OPTIONS = ("width", "dropout")
"""Command-line options every architecture's settings take (``--width``, ``--dropout``)."""
MODEL_OPTIONS: dict[str, tuple[str, ...]] = {
    "conv": ("pooling", "segments"), "tcn": ("dilations",),
    "dual_shape": ("pooling", "segments", "dynamic_width", "dynamic_embedding_dim", "dynamic_weight", "smoothing_kernel"),
}
"""Each architecture's own options, named like its settings fields; an architecture missing here takes
only the shared ones. A new option needs its ``group.add_argument`` in `add_model_arguments` too."""


def add_model_arguments(parser: argparse.ArgumentParser) -> None:
    """``--model`` and every architecture's options (all default to None: the settings' own defaults)."""
    group = parser.add_argument_group("architecture")
    group.add_argument("--model", choices=list(ARCHITECTURES), default=DEFAULT_ARCHITECTURE,
                       help=f"encoder architecture (default {DEFAULT_ARCHITECTURE}); "
                            "conv embeds a resampled window, tcn is a causal streaming encoder on native frames")
    group.add_argument("--width", type=int, help=f"channels per frame (default {ConvSettings.width})")
    group.add_argument("--dropout", type=float, help=f"dropout inside the blocks (default {ConvSettings.dropout})")
    group.add_argument("--pooling", choices=("mean", "segments", "flatten"),
                       help="conv / dual_shape: how frames are pooled (defaults: mean / segments)")
    group.add_argument("--segments", type=int, help=f"conv / dual_shape: parts for segment pooling (default {ConvSettings.segments})")
    group.add_argument("--dynamic-width", type=int, help=f"dual_shape: dynamic branch channels (default {DualShapeSettings.dynamic_width})")
    group.add_argument("--dynamic-embedding-dim", type=int,
                       help=f"dual_shape: dynamic embedding dimensions (default {DualShapeSettings.dynamic_embedding_dim})")
    group.add_argument("--dynamic-weight", type=float,
                       help=f"dual_shape: fixed dynamic share of squared distance (default {DualShapeSettings.dynamic_weight})")
    group.add_argument("--smoothing-kernel", type=int,
                       help=f"dual_shape: odd dynamic smoothing width in resampled frames (default {DualShapeSettings.smoothing_kernel})")
    group.add_argument("--dilations", type=int, nargs="+",
                       help=f"tcn only: one causal block per dilation (default {' '.join(map(str, TCNSettings.dilations))}, "
                            f"a {TCNSettings().receptive_field}-frame receptive field)")


def model_settings(args: argparse.Namespace):
    """The chosen architecture's settings from the parsed options; raises ValueError for an option
    that belongs to another architecture."""
    own = MODEL_OPTIONS.get(args.model, ())
    for name, options in MODEL_OPTIONS.items():
        for option in options:
            if name != args.model and option not in own and getattr(args, option) is not None:
                raise ValueError(f"--{option} applies to --model {name}, not {args.model}")
    given = {k: getattr(args, k) for k in (*SHARED_MODEL_OPTIONS, *own) if getattr(args, k) is not None}
    return ARCHITECTURES[args.model].settings(**{k: tuple(v) if isinstance(v, list) else v for k, v in given.items()})


def build_parser() -> argparse.ArgumentParser:
    """The command line of ``python -m gesture.encoder.train``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name", help="run name: output goes to runs/<name>/")
    parser.add_argument("--gestures", default="asl_train", help="training gestures: a preset or presets joined by +")
    parser.add_argument("--seed", type=int, default=TrainSettings.seed)
    parser.add_argument("--background-weight", type=float, default=TrainSettings.background_weight)
    parser.add_argument("--steps", type=int, default=TrainSettings.steps)
    parser.add_argument("--episode-gestures", type=int, default=EncoderSettings.episode_gestures)
    parser.add_argument("--query-subject", choices=("any", "same", "different"), default=EncoderSettings.query_subject)
    parser.add_argument("--position", action="store_true",
                        help="append the wrist's image position to every frame (2 extra feature columns)")
    parser.add_argument("--asl-trim", type=float, default=None, metavar="HAND_SIZES",
                        help="trim ASL signs to frames within this many hand sizes of the wrist's highest point (e.g. 1.5)")
    parser.add_argument("--asl-split", choices=list(SPLITS), default=DEFAULT_SPLIT,
                        help="ASL training data: 'signers' (default) trains on the training signers only, never on an "
                             "evaluation sign; 'clips' trains on every clip the ASL val/test sets do not use (about 1.7x "
                             "the clips; use with --gestures asl_all; ASL val/test then score seen signs)")
    parser.add_argument("--augment", default="",
                        help=f"training augmentation: 'all' or a comma list of {list(AUGMENTATIONS)} (default: none)")
    parser.add_argument("--dataset-weights", default="", metavar="NAME=W,...",
                        help="share of episodes per training dataset, e.g. asl=0.7,jester=0.3 (normalized; "
                             "default: proportional to each dataset's number of training gestures)")
    parser.add_argument("--weight-decay", type=float, default=TrainSettings.weight_decay)
    add_model_arguments(parser)
    return parser


def parse_weights(spec: str) -> tuple[tuple[str, float], ...]:
    """``"asl=0.7,jester=0.3"`` -> ``(("asl", 0.7), ("jester", 0.3))``; ``""`` -> ``()``."""
    pairs = []
    for item in filter(None, spec.split(",")):
        name, _, weight = item.partition("=")
        try:
            pairs.append((name.strip(), float(weight)))
        except ValueError:
            raise ValueError(f"bad dataset weight {item!r}; expected NAME=WEIGHT") from None
    return tuple(pairs)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    ts = TrainSettings(background_weight=args.background_weight, steps=args.steps, seed=args.seed,
                       weight_decay=args.weight_decay)
    try:
        model = model_settings(args)
    except ValueError as e:
        parser.error(str(e))
    settings = EncoderSettings(train_gestures=gestures(args.gestures),
                               episode_gestures=args.episode_gestures, query_subject=args.query_subject,
                               model=model, position=args.position, asl_trim=args.asl_trim, asl_split=args.asl_split,
                               dataset_weights=parse_weights(args.dataset_weights), **augmentation(args.augment))
    print(f"{settings}\n{ts}\ndevice {default_device()}")
    train(settings, ts, RUNS_DIR / args.name)


if __name__ == "__main__":
    main()
