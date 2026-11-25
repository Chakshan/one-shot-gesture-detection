"""Tables and plots for a run, from the files training and `gesture.encoder.evaluate` wrote.

Run ``uv run python -m gesture.encoder.report <run> [--step N]`` (default: the last evaluated
step). It only reads ``metrics.csv`` and ``eval/step_N/{predictions,sets}.csv`` and writes
``runs/<run>/report/``:

- ``summary.md``: per set, the encoder's accuracy next to its baselines, its gain over the
  untrained mean (what training transferred) and its gap to DTW (whether it is useful yet); per
  gesture the same; the most confused pairs for the encoder and DTW.
- ``curves.png``: the losses of every logged set over training, then one accuracy panel per logged
  set (``settings.json`` lists them) with that set's baselines as reference lines.
- ``confusion_<set>.png``: row-normalized confusion matrices, encoder beside DTW: a confusion both
  make points to the input (features, window, labels), one only the encoder makes to training.

Read gains against the untrained seeds' spread and the set's distinct pairs (``sets.csv``).
"""

import argparse
import csv
import dataclasses
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from gesture.data.datasets import ALL_CODES  # noqa: E402
from gesture.encoder.settings import EncoderSettings  # noqa: E402
from gesture.encoder.train import RUNS_DIR, TrainSettings  # noqa: E402

MAX_ANNOTATED_CLASSES = 12
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e6e5e0"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")  # logged sets in order (fit first); fixed categorical order
METHOD_NAMES = {"encoder": "Encoder", "dtw": "DTW"}
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#9ec5f4", "#2a78d6", "#104281"])


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def label_order(labels) -> list[str]:
    """Gestures in class-code order, each followed by its synthetic variants (``+drift<angle>``,
    then ``+roll<degrees>``), each kind by its number."""
    def key(label):
        base, _, variant = label.partition("+")
        kind = next((k for k in ("drift", "roll") if variant.startswith(k)), "")
        return ALL_CODES.index(base), ("", "drift", "roll").index(kind), float(variant[len(kind):] or 0)
    return sorted(set(labels), key=key)


def accuracy(rows) -> float:
    return float(np.mean([r["true"] == r["predicted"] for r in rows])) if rows else float("nan")


class Results:
    """Predictions grouped by set and method; ``untrained_*`` seeds stay separate."""

    def __init__(self, predictions: list[dict], sets: list[dict]) -> None:
        self.sets = {s["set"]: s for s in sets}
        self.rows: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for r in predictions:
            self.rows[r["set"], r["method"]].append(r)
        self.untrained = sorted({m for _, m in self.rows if m.startswith("untrained_")})

    def acc(self, set_name: str, method: str, gesture: str | None = None) -> float:
        return accuracy([r for r in self.rows[set_name, method] if gesture is None or r["true"] == gesture])

    def untrained_acc(self, set_name: str, gesture: str | None = None) -> np.ndarray:
        return np.array([self.acc(set_name, m, gesture) for m in self.untrained])

    def gestures(self, set_name: str) -> list[str]:
        return label_order(r["true"] for r in self.rows[set_name, "encoder"])

    def confusion(self, set_name: str, method: str) -> tuple[list[str], np.ndarray]:
        labels = self.gestures(set_name)
        index = {g: i for i, g in enumerate(labels)}
        counts = np.zeros((len(labels), len(labels)), int)
        for r in self.rows[set_name, method]:
            counts[index[r["true"]], index[r["predicted"]]] += 1
        return labels, counts


def _f(x: float) -> str:
    return "–" if np.isnan(x) else f"{x:.3f}"


def _signed(x: float) -> str:
    return "–" if np.isnan(x) else f"{x:+.3f}"


def top_confusions(res: Results, set_name: str, method: str, n: int = 3) -> str:
    rows = res.rows[set_name, method]
    totals = Counter(r["true"] for r in rows)
    wrong = Counter((r["true"], r["predicted"]) for r in rows if r["true"] != r["predicted"])
    ranked = sorted(wrong.items(), key=lambda kv: kv[1] / totals[kv[0][0]], reverse=True)[:n]
    return ", ".join(f"{t} → {p} {c / totals[t]:.0%} ({c}/{totals[t]})" for (t, p), c in ranked) or "none"


def changed_settings(config: dict) -> list[str]:
    """``name value`` for every setting of the run that differs from its default (gestures aside)."""
    defaults = json.loads(json.dumps({"settings": dataclasses.asdict(EncoderSettings()),
                                      "train_settings": dataclasses.asdict(TrainSettings())}))
    out = []
    for group in ("settings", "train_settings"):
        values, base = dict(config[group]), dict(defaults[group])
        if group == "settings":
            values.pop("train_gestures"), values.pop("heldout_gestures")
            values |= {f"model.{k}": v for k, v in values.pop("model").items()}
            base |= {f"model.{k}": v for k, v in base.pop("model").items()}
        out += [f"{k} {v}" for k, v in values.items() if base.get(k) != v]
    return out


def summary_markdown(run: str, step: str, config: dict, res: Results) -> str:
    s = config["settings"]
    lines = [f"# {run}, {step}", "",
             f"Training gestures {', '.join(s['train_gestures'])}; "
             f"held out {', '.join(s['heldout_gestures'])}. "
             f"Changed from the defaults: {'; '.join(changed_settings(config)) or 'nothing'}.", "",
             "Accuracy = share of queries whose nearest support is their own gesture. Gain = encoder minus the "
             f"untrained mean ({len(res.untrained)} seeds; their range is the initialization noise). "
             "Compare a set with its own baselines, not with other sets (way and gestures differ).", "",
             "## Sets", "",
             "| set | way | distinct pairs | chance | encoder | untrained mean [range] | raw | DTW "
             "| gain over untrained | encoder − DTW |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for name, info in res.sets.items():
        u, enc, dtw = res.untrained_acc(name), res.acc(name, "encoder"), res.acc(name, "dtw")
        lines.append(f"| `{name}` | {info['way']} | {info['distinct_pairs']} | {1 / int(info['way']):.3f} "
                     f"| **{_f(enc)}** | {_f(u.mean())} [{_f(u.min())}–{_f(u.max())}] | {_f(res.acc(name, 'raw'))} | {_f(dtw)} "
                     f"| {_signed(enc - u.mean())} | {_signed(enc - dtw)} |")
    for name in res.sets:
        lines += ["", f"## `{name}`", "",
                  "| gesture | queries | encoder | untrained mean | raw | DTW | gain over untrained | encoder − DTW |",
                  "|---|---|---|---|---|---|---|---|"]
        for g in res.gestures(name):
            enc, u, dtw = res.acc(name, "encoder", g), res.untrained_acc(name, g).mean(), res.acc(name, "dtw", g)
            n = sum(r["true"] == g for r in res.rows[name, "encoder"])
            lines.append(f"| {g} | {n} | **{_f(enc)}** | {_f(u)} | {_f(res.acc(name, 'raw', g))} | {_f(dtw)} "
                         f"| {_signed(enc - u)} | {_signed(enc - dtw)} |")
        lines += ["", f"Most confused (true → predicted, share of that gesture's queries): "
                      f"encoder {top_confusions(res, name, 'encoder')}; DTW {top_confusions(res, name, 'dtw')}."]
    return "\n".join(lines) + "\n"


def _style(ax, xlabel: str, ylabel: str, title: str) -> None:
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", color=INK)


def plot_curves(metrics: list[dict], logged: list[str], res: Results | None, path: Path) -> None:
    """Loss of every logged set, then one accuracy panel per logged set with its own baselines."""
    def col(key):
        return np.array([float(r[key]) if r[key] not in ("", "nan") else np.nan for r in metrics])

    step = col("step")
    color = {name: SERIES[i % len(SERIES)] for i, name in enumerate(logged)}
    fig, axes = plt.subplots(1, 1 + len(logged), figsize=(4.3 * (1 + len(logged)), 4.4), layout="constrained")
    loss_ax, acc_axes = axes[0], axes[1:]
    loss_ax.plot(step, col("train_proto"), color=MUTED, lw=1.5, ls="--", label="training batches (dropout on)")
    for name in logged:
        loss_ax.plot(step, col(f"{name.replace('/', '_')}_proto"), color=color[name], lw=2, marker="o", ms=3,
                     label=name)
    _style(loss_ax, "training step", "prototype loss (cross-entropy)", "Loss")
    loss_ax.set_ylim(0, None)
    loss_ax.legend(frameon=False, fontsize=8)

    for ax, name in zip(acc_axes, logged):
        if res is not None and (name, "dtw") in res.rows:
            u = res.untrained_acc(name)
            ax.axhspan(u.min(), u.max(), color=GRID, label=f"untrained encoder ({len(u)} seeds)")
            ax.axhline(res.acc(name, "dtw"), color=MUTED, lw=1.2, ls="--", label="DTW")
            ax.axhline(res.acc(name, "raw"), color=MUTED, lw=1.2, ls=":", label="raw features")
            ax.axhline(1 / int(res.sets[name]["way"]), color=MUTED, lw=0.8, ls="-.", label="chance")
        ax.plot(step, col(f"{name.replace('/', '_')}_accuracy"), color=color[name], lw=2, marker="o", ms=3,
                label="encoder")
        _style(ax, "training step", "1-shot accuracy", name)
        ax.set_ylim(0, 1)
    handles, labels = acc_axes[0].get_legend_handles_labels()
    labels = ["encoder (this panel's set)" if lab == "encoder" else lab for lab in labels]
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), frameon=False, fontsize=8.5)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_confusions(res: Results, set_name: str, path: Path) -> None:
    labels = res.gestures(set_name)
    size = max(4.5, 0.32 * len(labels) + 2)
    fig, axes = plt.subplots(1, 2, figsize=(2 * size + 1.5, size + 0.6), layout="constrained")
    for ax, method in zip(axes, ("encoder", "dtw")):
        _, counts = res.confusion(set_name, method)
        share = counts / np.maximum(counts.sum(1, keepdims=True), 1)
        image = ax.imshow(share, cmap=SEQUENTIAL, vmin=0, vmax=1)
        ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=8)
        ax.set_yticks(range(len(labels)), labels, fontsize=8)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"{METHOD_NAMES[method]} · accuracy {res.acc(set_name, method):.3f}", loc="left", color=INK,
                     fontsize=10)
        if len(labels) <= MAX_ANNOTATED_CLASSES:
            for i in range(len(labels)):
                for j in range(len(labels)):
                    if counts[i, j]:
                        ax.text(j, i, f"{share[i, j]:.0%}", ha="center", va="center", fontsize=7,
                                color="white" if share[i, j] > 0.5 else INK)
    fig.colorbar(image, ax=axes, shrink=0.8, label="share of the true gesture's queries")
    fig.suptitle(f"{set_name}: confusion (rows sum to 1)", x=0.01, ha="left", color=INK, fontsize=11)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def report_run(run_dir: Path, step: int | None = None) -> Path:
    """Write ``run_dir/report/``; works without an evaluation (curves only)."""
    config = json.loads((run_dir / "settings.json").read_text())
    metrics = read_csv(run_dir / "metrics.csv")
    evaluated = sorted((run_dir / "eval").glob("step_*")) if step is None else [run_dir / "eval" / f"step_{step:05d}"]
    out = run_dir / "report"
    out.mkdir(exist_ok=True)
    res = None
    if evaluated and (evaluated[-1] / "predictions.csv").exists():
        res = Results(read_csv(evaluated[-1] / "predictions.csv"), read_csv(evaluated[-1] / "sets.csv"))
        (out / "summary.md").write_text(summary_markdown(run_dir.name, evaluated[-1].name, config, res))
        for name in res.sets:
            plot_confusions(res, name, out / f"confusion_{name.replace('/', '_')}.png")
    plot_curves(metrics, config["logged_sets"], res, out / "curves.png")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", help="run name (runs/<run>/)")
    parser.add_argument("--step", type=int, help="evaluated step (default: the last)")
    args = parser.parse_args()
    print(report_run(RUNS_DIR / args.run, args.step))


if __name__ == "__main__":
    main()
