"""Train an encoder on episodes (`gesture.encoder.sampler`) with L_proto + lambda * L_bg.

Each step embeds ``episodes_per_step`` episodes in one forward pass (a speed trick only: losses
stay per episode, see `gesture.encoder.losses`), with AdamW and a cosine learning-rate decay.

Episodes come from a `gesture.encoder.sampler.MixedSampler` (one dataset per episode).

Every ``validate_every`` steps it saves a checkpoint and logs, on fixed episode sets
(`gesture.encoder.eval_sets.logged_sets`, independent of the training seed): ``fit`` (the training
task, frozen, scored in eval mode, so unlike the ``train_*`` batch averages it is comparable with
validation) and every held-out cross-person validation set (held-out gestures on a dataset's
validation subjects; IPN's use the evaluated gestures' labels on training-split subjects, the same
mild leak as tuning DTW's threshold on training subjects). Columns are ``<set>_<score>`` with the
set name's slashes as underscores (``fit_accuracy``, ``val_ipn_heldout_different_accuracy``); the
set names are listed in ``settings.json`` under ``logged_sets``. Scores: the losses, 1-shot
accuracy (the query's nearest prototype is its own) and background rejection (share of background
windows at least ``margin`` from every prototype). Fuller scoring of checkpoints is
`gesture.encoder.evaluate`.

Run ``uv run python -m gesture.encoder.train <run> --gestures <preset> [--seed N] [--background-weight 0]``
(presets: `gesture.encoder.presets`); output goes to ``runs/<run>/`` (``settings.json``,
``metrics.csv``, ``step_*.pt``).
"""

import argparse
import csv
import dataclasses
import json
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from gesture.config import REPO_ROOT
from gesture.data.recording import Source
from gesture.encoder.eval_sets import logged_sets, sample_episodes
from gesture.encoder.losses import background_loss, prototype_loss, squared_distances
from gesture.encoder.models import build_model
from gesture.encoder.models.conv import ConvSettings
from gesture.encoder.presets import gestures
from gesture.encoder.sampler import Episode, MixedSampler, RecordingPool
from gesture.encoder.settings import AUGMENTATIONS, EncoderSettings, augmentation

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
    steps: int = 10_000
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
    return tuple(chunk.reshape(*shape, -1) for chunk, shape in zip(torch.split(z, sizes), shapes))


@torch.no_grad()
def validate(model: torch.nn.Module, batch: dict[str, torch.Tensor], ts: TrainSettings) -> dict[str, float]:
    model.eval()
    support, query, background = embed(model, batch)
    labels = torch.arange(support.shape[1], device=support.device)
    nearest_bg = squared_distances(background, support).min(-1).values
    return {
        "proto": prototype_loss(support, query, ts.temperature).item(),
        "bg": background_loss(support, background, ts.margin).item(),
        "accuracy": (squared_distances(query, support).argmin(-1) == labels).float().mean().item(),
        "rejection": (nearest_bg >= ts.margin).float().mean().item(),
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
    s = ckpt["settings"]
    model_settings = {ConvSettings.__name__: ConvSettings}[ckpt["model_type"]](**_tuples(s["model"]))
    settings = EncoderSettings(**_tuples({k: v for k, v in s.items() if k != "model"}), model=model_settings)
    model = build_model(settings.model).to(device)
    model.load_state_dict(ckpt["model"])
    return model.eval(), settings


def train(settings: EncoderSettings, ts: TrainSettings, run_dir: Path, source: Source = "raw",
          data_dirs: Mapping[str, Path] | None = None, device: torch.device | None = None) -> torch.nn.Module:
    """Train, validate and checkpoint into ``run_dir`` (must not exist). Returns the final model.
    ``data_dirs`` overrides dataset folders (`gesture.data.datasets.dataset_dir`)."""
    device = device or default_device()
    run_dir.mkdir(parents=True)
    logged = logged_sets(settings)
    config = {"settings": dataclasses.asdict(settings), "model_type": type(settings.model).__name__,
              "train_settings": dataclasses.asdict(ts), "logged_sets": [s.name for s in logged]}
    (run_dir / "settings.json").write_text(json.dumps(config, indent=2))

    torch.manual_seed(ts.seed)
    pool = RecordingPool(settings, source, data_dirs)
    sampler = MixedSampler(pool.training(), settings, ts.seed, pool.background("train"))
    batches = {s.name.replace("/", "_"): to_tensors(sample_episodes(
        dataclasses.replace(s, episodes=ts.validation_episodes), settings, pool), device) for s in logged}

    model = build_model(settings.model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=ts.learning_rate, weight_decay=ts.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=ts.steps)

    scores = ("proto", "bg", "accuracy", "rejection")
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
        with open(run_dir / "metrics.csv", "a", newline="") as f:
            csv.DictWriter(f, fields).writerow(row)
        print("  ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()))
        torch.save({**config, "step": step, "model": model.state_dict()}, run_dir / f"step_{step:05d}.pt")
        sums, count = np.zeros(2), 0

    checkpoint(0)
    for step in range(1, ts.steps + 1):
        model.train()
        support, query, background = embed(model, to_tensors([sampler.sample() for _ in range(ts.episodes_per_step)], device))
        proto = prototype_loss(support, query, ts.temperature)
        bg = background_loss(support, background, ts.margin)
        loss = proto + ts.background_weight * bg
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        sums += [proto.item(), bg.item()]
        count += 1
        if step % ts.validate_every == 0 or step == ts.steps:
            checkpoint(step)
    return model.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name", help="run name: output goes to runs/<name>/")
    parser.add_argument("--gestures", default="ipn7", help="training gestures: a preset or presets joined by +")
    parser.add_argument("--heldout", default="heldout", help="held-out gestures: a preset or presets joined by +")
    parser.add_argument("--seed", type=int, default=TrainSettings.seed)
    parser.add_argument("--background-weight", type=float, default=TrainSettings.background_weight)
    parser.add_argument("--steps", type=int, default=TrainSettings.steps)
    parser.add_argument("--drift-directions", type=int, default=EncoderSettings.drift_directions)
    parser.add_argument("--episode-gestures", type=int, default=EncoderSettings.episode_gestures)
    parser.add_argument("--query-subject", choices=("any", "same", "different"), default=EncoderSettings.query_subject)
    parser.add_argument("--roll-degrees", type=float, nargs="*", default=list(EncoderSettings.roll_degrees),
                        help="synthetic roll classes, e.g. --roll-degrees 60 -60")
    parser.add_argument("--augment", default="", help=f"training augmentation: 'all' or a comma list of {list(AUGMENTATIONS)}")
    parser.add_argument("--width", type=int, default=ConvSettings.width)
    parser.add_argument("--dropout", type=float, default=ConvSettings.dropout)
    parser.add_argument("--pooling", choices=("mean", "segments", "flatten"), default=ConvSettings.pooling)
    parser.add_argument("--segments", type=int, default=ConvSettings.segments)
    parser.add_argument("--weight-decay", type=float, default=TrainSettings.weight_decay)
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    ts = TrainSettings(background_weight=args.background_weight, steps=args.steps, seed=args.seed,
                       weight_decay=args.weight_decay)
    model = ConvSettings(width=args.width, dropout=args.dropout, pooling=args.pooling, segments=args.segments)
    settings = EncoderSettings(train_gestures=gestures(args.gestures), heldout_gestures=gestures(args.heldout),
                               drift_directions=args.drift_directions, episode_gestures=args.episode_gestures,
                               query_subject=args.query_subject, roll_degrees=tuple(args.roll_degrees),
                               model=model, **augmentation(args.augment))
    print(f"{settings}\n{ts}\ndevice {default_device()}")
    train(settings, ts, RUNS_DIR / args.name)


if __name__ == "__main__":
    main()
