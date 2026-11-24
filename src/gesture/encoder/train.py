"""Train an encoder on episodes (`gesture.encoder.sampler`) with L_proto + lambda * L_bg.

Each step embeds ``episodes_per_step`` episodes in one forward pass (a speed trick only: losses
stay per episode, see `gesture.encoder.losses`), with AdamW and a cosine learning-rate decay.

Every ``validate_every`` steps it saves a checkpoint and logs, on two fixed episode sets
(`gesture.encoder.eval_sets`; identical for every run): ``fit_*`` on ``fit`` (the training task,
frozen, scored in eval mode, so unlike the ``train_*`` batch averages it is comparable with
validation) and ``val_*`` on ``VALIDATION`` (held-out gestures on the validation subjects, support
and query from different people; this uses the evaluated gestures' labels on training-split
subjects, the same mild leak as tuning DTW's threshold on training subjects). Each logs the losses,
1-shot accuracy (the query's nearest prototype is its own) and background rejection (share of
background windows at least ``margin`` from every prototype). Fuller scoring of checkpoints is
`gesture.encoder.evaluate`.

Run ``uv run python -m gesture.encoder.train <run name> [--background-weight 0]``; output goes to
``runs/<run name>/`` (``settings.json``, ``metrics.csv``, ``step_*.pt``).
"""

import argparse
import csv
import dataclasses
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from gesture.config import DATA_DIR, REPO_ROOT
from gesture.data.recording import Source
from gesture.encoder.losses import background_loss, prototype_loss, squared_distances
from gesture.encoder.models import build_model
from gesture.encoder.models.conv import ConvSettings
from gesture.encoder.eval_sets import VALIDATION, fit_set, sample_episodes
from gesture.encoder.sampler import Episode, EpisodeSampler, training_recordings, validation_recordings
from gesture.encoder.settings import EncoderSettings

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
    validation_episodes: Episodes in each logged set (``fit`` and ``VALIDATION``).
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
    return {k: tuple(v) if isinstance(v, list) else v for k, v in d.items()}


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
          data_dir: Path = DATA_DIR, device: torch.device | None = None) -> torch.nn.Module:
    """Train, validate and checkpoint into ``run_dir`` (must not exist). Returns the final model."""
    device = device or default_device()
    run_dir.mkdir(parents=True)
    config = {"settings": dataclasses.asdict(settings), "model_type": type(settings.model).__name__,
              "train_settings": dataclasses.asdict(ts)}
    (run_dir / "settings.json").write_text(json.dumps(config, indent=2))

    torch.manual_seed(ts.seed)
    train_recs = training_recordings(settings, source, data_dir)
    sampler = EpisodeSampler(train_recs, settings, np.random.default_rng(ts.seed))
    logged = {
        "fit": (fit_set(settings), train_recs),
        "val": (VALIDATION, validation_recordings(settings, source, data_dir)),
    }
    batches = {prefix: to_tensors(sample_episodes(dataclasses.replace(es, episodes=ts.validation_episodes),
                                                  settings, recs), device)
               for prefix, (es, recs) in logged.items()}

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
    parser.add_argument("--background-weight", type=float, default=TrainSettings.background_weight)
    parser.add_argument("--steps", type=int, default=TrainSettings.steps)
    parser.add_argument("--drift-directions", type=int, default=EncoderSettings.drift_directions)
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    ts = TrainSettings(background_weight=args.background_weight, steps=args.steps)
    settings = EncoderSettings(drift_directions=args.drift_directions)
    print(f"{settings}\n{ts}\ndevice {default_device()}")
    train(settings, ts, RUNS_DIR / args.name)


if __name__ == "__main__":
    main()
