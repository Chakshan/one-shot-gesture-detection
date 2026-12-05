"""Render detection results from saved artifacts; never train, score or select thresholds."""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import math
import os
from pathlib import Path
import statistics
import time

ROOT = Path(__file__).resolve().parents[2]
METRICS = ("recall", "precision", "f1", "false_positives_per_minute", "true_positives",
           "false_positives", "misses", "minutes", "threshold", "timing_median_s")
NOTE = ("Thresholds were selected on validation and frozen before test evaluation. "
        "The FP/min budget is a validation selection ceiling, not a test guarantee. "
        "Values are means ± sample SD across completed training seeds; no SD is shown for one seed. "
        "Seeds reuse the same evaluation footage: this spread is not a confidence interval. "
        "DTW is evaluated once and has no training seed. FP/min uses total stream duration.")


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_write(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(value)
    tmp.replace(path)


def load_measurements(registry, root=ROOT):
    """Use explicit locations, validate certificates, and include DTW only once."""
    rows, pending = [], []
    ids = [r["id"] for r in registry["runs"]]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate run IDs in registry")
    references = [r for r in registry["runs"] if r["method"] == "dtw"]
    if len(references) != 1:
        raise ValueError("registry must contain exactly one seed-independent DTW reference")
    for run in registry["runs"]:
        summaries = {}
        for split in ("validation", "test"):
            location = run.get(f"{split}_dir")
            if location is None:
                continue
            directory = root / location
            if not (directory / "summary.json").exists():
                pending.append({"id": run["id"], "split": split, "directory": location})
                continue
            summary, config = read(directory / "summary.json"), read(directory / "config.json")
            context = config["cache_key" if split == "validation" else "test_context"]
            if context["suite_sha256"] != registry["suite_sha256"][split]:
                raise ValueError(f"{directory}: wrong {split} suite hash")
            method = run["method"]
            if split == "test":
                certificate = read(directory / "thresholds.json")
                val_dir = root / run["validation_dir"]
                if "validation" not in summaries:
                    raise ValueError(f"{directory}: registered validation results are missing")
                if config["threshold_selection_on_test"] is not False or certificate["selected_on"] != "validation":
                    raise ValueError(f"{directory}: test threshold selection is forbidden")
                for key, file in (("validation_summary_sha256", "summary.json"),
                                  ("validation_config_sha256", "config.json")):
                    if certificate[key] != digest(val_dir / file):
                        raise ValueError(f"{directory}: certificate does not match registered validation {file}")
                if (certificate["validation_suite_sha256"] != registry["suite_sha256"]["validation"]
                        or config["thresholds_sha256"] != digest(directory / "thresholds.json")
                        or config["checkpoint_sha256"] != certificate["checkpoint_sha256"]
                        or certificate["checkpoint_sha256"] != read(val_dir / "config.json")["cache_key"]["checkpoint_sha256"]):
                    raise ValueError(f"{directory}: invalid frozen threshold provenance")
            for policy, result in summary[method].items():
                tau = result["threshold"]
                if split == "test":
                    if (tau != certificate["methods"][method][policy]["threshold"]
                            or tau != summaries["validation"][method][policy]["threshold"]):
                        raise ValueError(f"{directory}: test threshold differs from frozen validation threshold")
                for aggregate in result["aggregates"]:
                    if aggregate["threshold"] != tau:
                        raise ValueError(f"{directory}: inconsistent aggregate threshold")
                    if any(v is not None and not math.isfinite(v) for k, v in aggregate.items() if k in METRICS):
                        raise ValueError(f"{directory}: nonfinite metric")
                    rows.append({**{k: v for k, v in run.items() if not k.endswith("_dir")},
                                 "split": split, **aggregate})
            summaries[split] = summary
    return rows, pending


def select(rows, filters):
    unknown = set(filters) - set(rows[0]) if rows else set()
    if unknown:
        raise ValueError(f"unknown filter columns: {sorted(unknown)}")
    return [r for r in rows if all(r[k] in v if isinstance(v, list) else r[k] == v
                                 for k, v in filters.items())]


def summarize(rows, expected_seeds):
    """Aggregate by configuration only after selecting exactly one evaluation slice."""
    groups = {}
    for row in rows:
        groups.setdefault(row["configuration"], []).append(row)
    result = []
    for name, members in groups.items():
        for dimension in ("architecture", "background_weight", "negative_policy", "method", "split", "policy", "group", "condition"):
            if len({r[dimension] for r in members}) != 1:
                raise ValueError(f"{name}: select one {dimension} before aggregating seeds")
        seeds = [r["seed"] for r in members]
        if len(seeds) != len(set(seeds)):
            raise ValueError(f"{name}: duplicate training seed")
        if members[0]["method"] == "dtw":
            if seeds != [None]:
                raise ValueError("DTW must have one seed-independent measurement")
        elif not set(seeds) <= set(expected_seeds):
            raise ValueError(f"{name}: unexpected seeds {seeds}")
        metadata = {k: v for k, v in members[0].items() if k not in METRICS and k not in ("id", "seed", "study")}
        stats = {}
        for key in METRICS:
            values = [r[key] for r in members if r[key] is not None]
            complete = len(values) == len(members)
            stats[key] = {"mean": statistics.mean(values) if complete else None,
                          "sd": statistics.stdev(values) if complete and len(values) > 1 else None,
                          "n_valid": len(values)}
        result.append({**metadata, "seeds": sorted(seeds) if seeds != [None] else [],
                       "n": len(members), "expected_n": len(expected_seeds), "metrics": stats})
    return sorted(result, key=lambda r: (r["architecture"] == "dtw", r["architecture"], r["background_weight"] or 0))


def paired_splits(rows):
    """Compare validation and test using the same completed run IDs on each side."""
    val_ids = {r["id"] for r in rows if r["split"] == "validation"}
    test_ids = {r["id"] for r in rows if r["split"] == "test"}
    return [r for r in rows if r["id"] in val_ids & test_ids]


def cell(row, column, labels):
    key, fmt = column["key"], column.get("format", "text")
    if key == "n":
        if row["method"] == "dtw":
            return "—"
        return str(row["n"]) if row["n"] == row["expected_n"] else f'{row["n"]}/{row["expected_n"]}'
    if key in row["metrics"]:
        value = row["metrics"][key]["mean"]
        sd = row["metrics"][key]["sd"] if column.get("spread", True) else None
    else:
        value, sd = row[key], None
    if value is None:
        return "—"
    if fmt == "text":
        return labels.get(key, {}).get(str(value), str(value))
    if fmt not in ("number", "percent"):
        raise ValueError(f"unknown cell format {fmt}")
    factor, decimals = (100 if fmt == "percent" else 1), column.get("decimals", 2)
    rendered = f"{value * factor:.{decimals}f}"
    return rendered if sd is None else rendered + f" ± {sd * factor:.{decimals}f}"


def csv_text(headers, rows):
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(headers)
    writer.writerows(rows)
    return buffer.getvalue()


def latex_escape(value):
    escapes = {"&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#", "$": r"\$",
               "{": r"\{", "}": r"\}", "±": r"$\pm$", "—": "--", "\\": r"\textbackslash{}"}
    return "".join(escapes.get(c, c) for c in value)


def render_table(out, spec, rows, labels, note=NOTE):
    columns = spec["columns"]
    headers = [c["label"] for c in columns]
    values = [[cell(r, c, labels) for c in columns] for r in rows]
    name = spec["name"]
    atomic_write(out / f"{name}.csv", csv_text(headers, values))
    md = "\n".join("| " + " | ".join(row) + " |" for row in [headers, ["---"] * len(headers), *values])
    atomic_write(out / f"{name}.md", spec["title"] + "\n\n" + md + "\n\n" + note + "\n")
    tex = [r"\begin{tabular}{" + "l" * len(headers) + "}", r"\toprule"]
    tex += [" & ".join(map(latex_escape, headers)) + r" \\", r"\midrule"]
    tex += [" & ".join(map(latex_escape, row)) + r" \\" for row in values]
    tex += [r"\bottomrule", r"\end{tabular}", "% " + note]
    atomic_write(out / f"{name}.tex", "\n".join(tex) + "\n")
    table = "<table><thead><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in headers) + "</tr></thead><tbody>"
    table += "".join("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in row) + "</tr>" for row in values)
    return table + "</tbody></table>"


def figures(out, rows, config):
    os.environ.setdefault("MPLCONFIGDIR", str(out.resolve() / ".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = config["style"]
    plt.rcParams.update({"font.size": style["font_size"], "svg.fonttype": "none"})
    links = []
    for spec in config.get("figures", []):
        subset = select(rows, spec["filters"])
        name = spec["name"]
        kind = spec["kind"]
        if kind == "recall_fp":
            fig, ax = plt.subplots(figsize=spec["size"])
            for item in summarize(subset, spec["expected_seeds"]):
                members = [r for r in subset if r["configuration"] == item["configuration"]]
                color = style["colors"][item["configuration"]]
                x, y = item["metrics"]["false_positives_per_minute"], item["metrics"]["recall"]
                ax.scatter([r["false_positives_per_minute"] for r in members], [100*r["recall"] for r in members],
                           color=color, alpha=.4, s=25)
                ax.errorbar(x["mean"], 100*y["mean"], xerr=x["sd"],
                            yerr=None if y["sd"] is None else 100*y["sd"], fmt="D", capsize=3,
                            color=color, label=config["labels"]["configuration"][item["configuration"]])
            ax.axvline(spec["validation_ceiling"], color="grey", ls="--", lw=1, label="Validation selection ceiling")
            ax.set(xlabel="Actual false positives / stream minute (test)", ylabel="Target recall (%)", ylim=(0, 100), xlim=(0, None))
            ax.legend(fontsize=style["font_size"]-1)
        elif kind == "validation_test":
            subset = paired_splits(subset)
            val = summarize([r for r in subset if r["split"] == "validation"], spec["expected_seeds"])
            test = {r["configuration"]: r for r in summarize([r for r in subset if r["split"] == "test"], spec["expected_seeds"])}
            fig, axes = plt.subplots(1, 2, figsize=spec["size"])
            for ax, key, scale, label in zip(axes, ("recall", "false_positives_per_minute"), (100, 1), ("Recall (%)", "FP / stream minute")):
                for offset, split, color in ((-.16, "Validation", "#4477aa"), (.16, "Test", "#ee7733")):
                    items = val if split == "Validation" else [test[v["configuration"]] for v in val]
                    ax.bar([i+offset for i in range(len(items))], [r["metrics"][key]["mean"]*scale for r in items],
                           width=.3, color=color, label=split)
                    for i, item in enumerate(items):
                        metric = item["metrics"][key]
                        if metric["sd"] is not None:
                            ax.errorbar(i+offset, metric["mean"]*scale, yerr=metric["sd"]*scale,
                                        fmt="none", ecolor="black", capsize=3)
                ax.set_xticks(range(len(val)), [config["labels"]["configuration"][v["configuration"]] for v in val], rotation=28, ha="right")
                ax.set_ylabel(label)
                ax.legend()
            axes[0].set_ylim(0, 100)
        else:
            raise ValueError(f"unknown figure kind {kind}")
        fig.suptitle(spec["title"])
        fig.tight_layout()
        try:
            for fmt in style["formats"]:
                if fmt not in ("png", "svg", "pdf"):
                    raise ValueError(f"unsupported figure format {fmt}")
                fig.savefig(out / f"{name}.{fmt}", dpi=style["dpi"], bbox_inches="tight")
        finally:
            plt.close(fig)
        links.append((name, spec["title"]))
    return links


def build(registry_path, config_path, out, root=ROOT):
    registry, config = read(registry_path), read(config_path)
    rows, pending = load_measurements(registry, root)
    out.mkdir(parents=True, exist_ok=True)
    for name, value in (("presentation.json", config), ("runs.json", registry)):
        atomic_write(out / name, json.dumps(value, indent=2) + "\n")
    headers = list(rows[0]) if rows else []
    atomic_write(out / "measurements.csv", csv_text(headers, [[r[h] for h in headers] for r in rows]))
    tables, sections = {}, []
    for spec in config["tables"]:
        if isinstance(spec["columns"], str):
            spec = {**spec, "columns": config["column_sets"][spec["columns"]]}
        table_rows = summarize(select(rows, spec["filters"]), spec["expected_seeds"])
        tables[spec["name"]] = table_rows
        rendered = render_table(out, spec, table_rows, config["labels"])
        sections.append(f'<h2>{html.escape(spec["title"])}</h2>{rendered}<p>' + " · ".join(
            f'<a href="{spec["name"]}.{ext}">{ext.upper()}</a>' for ext in ("csv", "md", "tex")) + "</p>")
    batch_file = root / registry["batch_status"]
    batch = read(batch_file) if batch_file.exists() else {"status": "not_started"}
    manifest = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "note": NOTE,
                "registry_sha256": digest(registry_path), "config_sha256": digest(config_path),
                "suite_sha256": registry["suite_sha256"], "pending": pending, "batch": batch, "tables": tables}
    images = figures(out, rows, config)
    atomic_write(out / "summary.json", json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    page = ('<!doctype html><html lang="en"><meta charset="utf-8"><title>ASL detection results</title>'
            '<style>body{font:16px system-ui;max-width:1150px;margin:35px auto;padding:0 20px;color:#222}'
            'table{border-collapse:collapse}td,th{padding:9px 15px;border-bottom:1px solid #ddd;text-align:right}'
            'td:first-child,th:first-child{text-align:left}img{max-width:100%}.note{background:#eef3f8;padding:15px}</style>'
            '<h1>ASL detection results</h1>')
    complete = sum(j["status"] == "complete" for j in batch.get("jobs", []))
    page += f'<p>Updated {manifest["generated_utc"]}. Repeatability batch: {html.escape(batch["status"])}; {complete}/{len(batch.get("jobs", []))} jobs complete.</p>'
    page += '<p class="note">' + NOTE + ' Partial tables show completed seeds / planned seeds.</p>'
    page += "".join(sections)
    for name, title in images:
        page += f'<h2>{html.escape(title)}</h2><p>Small points are individual seeds; diamonds are means. Error bars show sample SD where available.</p>' if name == "recall_fp" else f'<h2>{html.escape(title)}</h2><p>Both splits use the same completed seeds per configuration.</p>'
        if "png" in config["style"]["formats"]:
            page += f'<img src="{name}.png" alt="{html.escape(title)}">'
        page += "<p>" + " · ".join(f'<a href="{name}.{fmt}">{fmt.upper()}</a>' for fmt in config["style"]["formats"]) + "</p>"
    page += '<p><a href="measurements.csv">All per-seed measurements</a> · <a href="summary.json">Numeric summaries and pending artifacts</a></p></html>'
    atomic_write(out / "index.html", page)
    return manifest


def fingerprint(registry_path, config_path, root):
    paths = {registry_path, config_path}
    registry = read(registry_path)
    paths.add(root / registry["batch_status"])
    for run in registry["runs"]:
        for split in ("validation", "test"):
            if run.get(f"{split}_dir"):
                paths.update(root / run[f"{split}_dir"] / f for f in ("summary.json", "config.json", "thresholds.json"))
    return [(str(p), p.stat().st_mtime_ns, p.stat().st_size) if p.exists() else (str(p), None, None) for p in sorted(paths)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=ROOT/"benchmarks/asl_detection/runs.json")
    parser.add_argument("--config", type=Path, default=ROOT/"reports/asl_detection.json")
    parser.add_argument("--out", type=Path, default=ROOT/"runs/asl_detection/reports")
    parser.add_argument("--watch", action="store_true", help="refresh on artifact/config changes until the batch finishes")
    args = parser.parse_args()
    previous = None
    while True:
        current = fingerprint(args.registry, args.config, ROOT)
        if current != previous:
            report = build(args.registry, args.config, args.out)
            print(f'{report["generated_utc"]}: refreshed {args.out}/index.html; {len(report["pending"])} pending artifacts', flush=True)
            previous = current
        if not args.watch or report["batch"]["status"] in ("complete", "failed", "stopped"):
            break
        time.sleep(30)


if __name__ == "__main__":
    main()
