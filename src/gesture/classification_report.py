"""Configurable tables and plots of saved ASL classification test accuracy; no inference."""
import argparse
import html
import json
import os
from pathlib import Path
import statistics
import time

from gesture.detection_report import ROOT, atomic_write, csv_text, digest, read, render_table, select

NOTE = ("Held-out ASL signs and people; cross-person, one-shot classification on known gesture windows. "
        "Top-1 accuracy chooses the nearest of 5, 10 or 20 supports, with no background rejection or detection timing. "
        "500 fixed episodes per task are shared by every model and DTW. Checkpoints are selected on validation only. "
        "Means ± sample SD describe training seeds on the same episodes, not independent test samples or confidence intervals. "
        "No SD is shown for one seed; DTW has no training seed. Supports and queries satisfy the existing tracking eligibility rules.")


def load_results(registry, out):
    records, pending = [], []
    tasks_path = out / "tasks.json"
    tasks_hash = digest(tasks_path) if tasks_path.exists() else None
    for run in registry["runs"]:
        directory = out / "evaluations" / run["id"]
        if not (directory / "summary.json").exists():
            pending.append(run["id"])
            continue
        record = read(directory / "summary.json")
        for key in ("id", "configuration", "architecture", "background_weight", "negative_policy", "method", "seed", "cohort"):
            if record[key] != run[key]:
                raise ValueError(f"{run['id']}: saved classification metadata differs from registry")
        if record["tasks_sha256"] != tasks_hash:
            raise ValueError(f"{run['id']}: classification episodes differ across models")
        if record["predictions_sha256"] != digest(directory/"predictions.csv"):
            raise ValueError(f"{run['id']}: saved classification predictions changed")
        for way, task in record["tasks"].items():
            if not 0 <= task["correct"] <= task["queries"] or task["accuracy"] != task["correct"]/task["queries"]:
                raise ValueError(f"{run['id']}: invalid {way}-way accuracy counts")
        records.append(record)
    return records, pending


def summarize(records, per_model=False):
    groups = {}
    for record in records:
        groups.setdefault(record["id"] if per_model else record["configuration"], []).append(record)
    rows = []
    for name, members in groups.items():
        if len({r["seed"] for r in members}) != len(members):
            raise ValueError(f"{name}: duplicate classification seed")
        if members[0]["method"] == "dtw" and (len(members) != 1 or members[0]["seed"] is not None):
            raise ValueError("DTW must be one seed-independent result")
        for key in ("architecture", "background_weight", "negative_policy", "method", "tasks_sha256"):
            if len({r[key] for r in members}) != 1:
                raise ValueError(f"{name}: cannot combine different {key}")
        if any(set(r["tasks"]) != set(members[0]["tasks"]) for r in members):
            raise ValueError("classification tasks differ across seeds")
        stats = {}
        for way in members[0]["tasks"]:
            values = [r["tasks"][way]["accuracy"] for r in members]
            stats[f"accuracy_{way}way"] = {"mean": statistics.mean(values),
                                           "sd": statistics.stdev(values) if len(values) > 1 else None}
        expected = 1 if per_model or members[0]["cohort"] != "main" else 3
        rows.append({**members[0], "metrics": stats, "n": len(members), "expected_n": expected,
                     "seeds": [r["seed"] for r in members]})
    return sorted(rows, key=lambda r: (r["method"] == "dtw", r["architecture"], r["background_weight"] or 0,
                                       r["negative_policy"], r["seed"] or 0))


def plot_accuracy(out, records, config):
    os.environ.setdefault("MPLCONFIGDIR", str(out.resolve()/".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = config["style"]
    plt.rcParams.update({"font.size": style["font_size"], "svg.fonttype": "none"})
    rows = summarize(select(records, {"cohort": "main"}))
    fig, axes = plt.subplots(1, 3, figsize=style["figure_size"], sharey=True)
    labels = config["labels"]["configuration"]
    for ax, way in zip(axes, (5, 10, 20)):
        for i, row in enumerate(rows):
            metric = row["metrics"][f"accuracy_{way}way"]
            color = style["colors"][row["configuration"]]
            ax.bar(i, 100*metric["mean"], color=color, alpha=.8, width=.65)
            values = [r["tasks"][str(way)]["accuracy"] for r in records if r["configuration"] == row["configuration"]]
            xs = [i+(j-(len(values)-1)/2)*.12 for j in range(len(values))]
            ax.scatter(xs, [100*v for v in values], s=18, color="black", zorder=3)
            if metric["sd"] is not None:
                ax.errorbar(i, 100*metric["mean"], yerr=100*metric["sd"], fmt="none", capsize=3, ecolor="black")
        ax.axhline(100/way, color="grey", ls="--", lw=1, label=f"Chance ({100/way:g}%)")
        ax.set_xticks(range(len(rows)), [labels[r["configuration"]] for r in rows], rotation=35, ha="right")
        ax.set_title(f"{way}-way · 1 shot")
        ax.set_ylim(0, 100)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Test top-1 accuracy (%)")
    fig.suptitle("Cross-person classification of held-out ASL signs")
    fig.tight_layout()
    for fmt in style["formats"]:
        if fmt not in ("png", "pdf", "svg"):
            raise ValueError(f"unsupported format {fmt}")
        fig.savefig(out/f"accuracy.{fmt}", dpi=style["dpi"], bbox_inches="tight")
    plt.close(fig)
    if config.get("weight_grid", {}).get("enabled"):
        fig, axes = plt.subplots(1, 3, figsize=style["figure_size"], sharey=True)
        for ax, way in zip(axes, (5, 10, 20)):
            for series in config["weight_grid"]["series"]:
                selected = sorted(select(records, {**series["filters"], "seed": 0}), key=lambda r: r["background_weight"])
                ax.plot([r["background_weight"] for r in selected], [100*r["tasks"][str(way)]["accuracy"] for r in selected],
                        label=series["label"], color=series["color"], marker=series["marker"], ls=series["linestyle"])
            reference = [r for r in records if r["method"] == "dtw"]
            if reference:
                ax.axhline(100*reference[0]["tasks"][str(way)]["accuracy"], color=style["colors"]["dtw"], ls=":", label="DTW")
            ax.set(title=f"{way}-way · seed 0", xlabel="Training background loss weight", ylim=(0, 100), xticks=[0, .1, .3, 1])
            ax.legend(fontsize=8)
        axes[0].set_ylabel("Test top-1 accuracy (%)")
        fig.suptitle("Classification accuracy across background-weight and negative-policy settings")
        fig.tight_layout()
        for fmt in style["formats"]:
            fig.savefig(out/f"background_weight.{fmt}", dpi=style["dpi"], bbox_inches="tight")
        plt.close(fig)


def build(registry_path, config_path, out):
    registry, config = read(registry_path), read(config_path)
    records, pending = load_results(registry, out)
    destination = out / "reports"
    destination.mkdir(parents=True, exist_ok=True)
    sections, tables = [], {}
    for spec in config["tables"]:
        spec = {**spec, "columns": config["column_sets"][spec["columns"]] if isinstance(spec["columns"], str) else spec["columns"]}
        selected = select(records, spec["filters"])
        rows = summarize(selected, per_model=spec.get("per_model", False))
        tables[spec["name"]] = rows
        rendered = render_table(destination, spec, rows, config["labels"], note=NOTE)
        sections.append(f'<h2>{html.escape(spec["title"])}</h2>{rendered}<p>' + " · ".join(
            f'<a href="{spec["name"]}.{fmt}">{fmt.upper()}</a>' for fmt in ("csv", "md", "tex")) + "</p>")
    if records:
        plot_accuracy(destination, records, config)
    raw = [{**{k: r[k] for k in ("id", "architecture", "background_weight", "negative_policy", "seed", "checkpoint_step") if k in r},
            "way": int(way), **task} for r in records for way, task in r["tasks"].items()]
    headers = list(dict.fromkeys(k for r in raw for k in r))
    atomic_write(destination/"measurements.csv", csv_text(headers, [[r.get(k) for k in headers] for r in raw]))
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    summary = {"generated_utc": stamp, "note": NOTE, "pending": pending, "tables": tables}
    atomic_write(destination/"summary.json", json.dumps(summary, indent=2, allow_nan=False)+"\n")
    atomic_write(destination/"presentation.json", json.dumps(config, indent=2)+"\n")
    page = ('<!doctype html><html lang="en"><meta charset="utf-8"><title>ASL classification test accuracy</title>'
            '<style>body{font:16px system-ui;max-width:1200px;margin:35px auto;padding:0 20px}'
            'table{border-collapse:collapse}td,th{padding:9px 12px;border-bottom:1px solid #ddd;text-align:right}'
            'td:first-child,th:first-child{text-align:left}img{max-width:100%}.note{padding:15px;background:#eef3f8}</style>'
            '<h1>ASL classification test accuracy</h1>')
    page += f'<p>Updated {stamp}; {len(records)}/{len(registry["runs"])} model/baseline results available.</p><p class="note">{NOTE}</p>'
    page += "".join(sections)
    if records:
        page += '<h2>Test accuracy by task</h2><p>Points show individual training seeds; bars show means, with sample SD where available.</p>'
        images = [("accuracy", "Classification accuracy on 5-, 10- and 20-way tasks")]
        if config.get("weight_grid", {}).get("enabled"):
            images.append(("background_weight", "Seed-0 background-weight comparison; lines connect evaluated weights"))
        for name, title in images:
            page += f"<h3>{html.escape(title)}</h3>"
            if "png" in config["style"]["formats"]:
                page += f'<img src="{name}.png" alt="{html.escape(title)}">'
            page += "<p>" + " · ".join(f'<a href="{name}.{fmt}">{fmt.upper()}</a>' for fmt in config["style"]["formats"]) + "</p>"
    page += '<p><a href="measurements.csv">Per-model measurements</a> · <a href="summary.json">Numeric summaries</a> · <a href="../tasks.json">Exact episode manifest and coverage</a></p></html>'
    atomic_write(destination/"index.html", page)
    print(f"{stamp}: classification report refreshed ({len(records)} available, {len(pending)} pending)", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=ROOT/"benchmarks/asl_detection/runs.json")
    parser.add_argument("--config", type=Path, default=ROOT/"reports/asl_classification.json")
    parser.add_argument("--out", type=Path, default=ROOT/"runs/asl_classification")
    args = parser.parse_args()
    build(args.registry, args.config, args.out)


if __name__ == "__main__":
    main()
