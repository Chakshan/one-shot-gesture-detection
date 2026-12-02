"""Export validation operating points and apply them unchanged to a held-out test suite.

    python -m gesture.test_detection export --run <run-directory> --validation-results <directory> --out <thresholds.json>
    python -m gesture.test_detection evaluate --run <run-directory> --thresholds <thresholds.json> --suite <test-streams> --out <results>

Test evaluation never sweeps or selects thresholds. FP/min ceilings describe validation
selection; actual test rates are reported even when they exceed those ceilings.
"""
import argparse
import ast
import dataclasses
import hashlib
import inspect
import json
import math
import tempfile
from pathlib import Path

import torch

from gesture.config import ASL_DIR, ASL_SOURCE_SPLITS, FPS, IPN_DIR
from gesture.data.audit import digest, json_text
from gesture.dtw import DTWDetector
from gesture.encoder.detector import EncoderDetector
from gesture.encoder.evaluate import checkpoint_path, write_csv
from gesture.encoder.train import load_checkpoint
from gesture.evaluation import EvalSettings, evaluate
from gesture.synthetic_detection import (event_details, exposure_rows, load_scores, metrics,
                                         save_scores, score_pair, scoring_code, evaluate_pooled)
from gesture.synthetic_suite_detection import read_suite, suite_aggregates

# Mathematical inference/matching code must agree with the validation run. Suite loading,
# report generation and path changes do not change the inference definition.
CORE_CODE = ("evaluation.py", "dtw.py", "data/features.py", "encoder/detector.py", "encoder/inputs.py",
             "encoder/models/conv.py", "encoder/models/blocks.py", "encoder/models/dual_shape.py",
             "encoder/settings.py", "encoder/train.py")
POLICIES = ("budget_0.1", "budget_0.5", "budget_1", "max_f1")


def scoring_behavior():
    """Fingerprint the wrappers that gate scores and attribute events, independent of loaders."""
    from gesture import synthetic_detection as core
    return {fn.__name__: hashlib.sha256(ast.dump(ast.parse(inspect.getsource(fn)),
                                               include_attributes=False).encode()).hexdigest()
            for fn in (core.score_pair, core.event_details, core.evaluate_pooled, core.metrics)}


def rules():
    return {k: v for k, v in dataclasses.asdict(EvalSettings()).items() if k != "gestures"}


def export_thresholds(run, validation_results, out, validation_suite, source_splits=ASL_SOURCE_SPLITS):
    """Bind validation-derived thresholds to the selected checkpoint and scoring rules."""
    if out.exists():
        raise FileExistsError(out)
    config_path = validation_results / "config.json"
    summary_path = validation_results / "summary.json"
    config = json.loads(config_path.read_text())
    summary = json.loads(summary_path.read_text())
    key = config["cache_key"]
    checkpoint = checkpoint_path(run)
    if key["checkpoint_sha256"] != digest(checkpoint):
        raise ValueError("validation results do not describe the selected checkpoint")
    if key["suite_sha256"] != digest(validation_suite / "suite.json"):
        raise ValueError("validation results describe a different suite")
    current = scoring_code()
    if any(key["scoring_code_sha256"][name] != current[name] for name in CORE_CODE):
        raise ValueError("inference or matching code changed since validation")
    if any({k: v for k, v in settings.items() if k != "gestures"} != rules()
           for settings in key["evaluation_settings"].values()):
        raise ValueError("validation scoring rules differ")
    suite_manifest = json.loads((validation_suite / "suite.json").read_text())
    for name, sha in suite_manifest["protocol_sha256"].items():
        if digest(source_splits / name) != sha:
            raise ValueError("validation suite uses different source assignments")
    methods = {}
    for method in ("encoder", "dtw"):
        methods[method] = {}
        for policy in POLICIES:
            point = summary[method][policy]
            if not math.isfinite(point["threshold"]) or point["threshold"] < 0:
                raise ValueError("invalid validation threshold")
            pooled = next(r for r in point["aggregates"] if r["group"] == "all" and r["condition"] == "pooled")
            methods[method][policy] = {"threshold": point["threshold"], "validation_metrics": pooled}
    certificate = {"schema_version": 1, "selected_on": "validation", "fps": FPS,
                   "checkpoint_sha256": digest(checkpoint), "checkpoint_step": config["checkpoint_step"],
                   "validation_suite_sha256": key["suite_sha256"],
                   "validation_config_sha256": digest(config_path), "validation_summary_sha256": digest(summary_path),
                   "source_splits_sha256": digest(source_splits / "splits.json"),
                   "evaluation_rules": rules(), "core_code_sha256": {n: current[n] for n in CORE_CODE},
                   "score_behavior_sha256": scoring_behavior(),
                   "methods": methods, "selection_rule": config["budget_rule"]}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json_text(certificate))
    return certificate


def evaluate_test_suite(suite, out, run, thresholds, source_splits=ASL_SOURCE_SPLITS,
                        data_dirs=None, device=torch.device("cpu"), dtw_from=None):
    if out.exists():
        raise FileExistsError(out)
    certificate = json.loads(thresholds.read_text())
    checkpoint = checkpoint_path(run, certificate["checkpoint_step"])
    if certificate["selected_on"] != "validation" or certificate["schema_version"] != 1:
        raise ValueError("thresholds must be selected on validation")
    if certificate["fps"] != FPS or certificate["evaluation_rules"] != rules():
        raise ValueError("test scoring rules differ from validation")
    if certificate["source_splits_sha256"] != digest(source_splits / "splits.json"):
        raise ValueError("test uses different source assignments")
    current = scoring_code()
    if any(certificate["core_code_sha256"][n] != current[n] for n in CORE_CODE):
        raise ValueError("inference or matching code differs from the threshold certificate")
    if certificate["score_behavior_sha256"] != scoring_behavior():
        raise ValueError("score gating or event attribution differs from validation thresholds")
    if digest(checkpoint) != certificate["checkpoint_sha256"]:
        raise ValueError("test checkpoint differs from the validation checkpoint")
    dirs = data_dirs or {"asl": ASL_DIR, "ipn": IPN_DIR}
    manifest, cases = read_suite(suite, source_splits, dirs, split="test")
    model, settings = load_checkpoint(checkpoint, device)
    pools = json.loads((source_splits / "splits.json").read_text())["asl"]["gestures"]
    if settings.asl_split != "signers" or set(settings.train_gestures) & (set(pools["val"]) | set(pools["test"])):
        raise ValueError("checkpoint does not hold out validation/test signs and people")
    if settings.asl_trim is not None or not settings.featurizer.uses_seconds:
        raise ValueError("test evaluator requires untrimmed duration-based windows")
    if any(settings.max_window_s > c["manifest"]["settings"]["replacement_margin_s"] for c in cases.values()):
        raise ValueError("model history exceeds test replacement isolation")
    eval_settings = {name: EvalSettings(gestures=tuple(c["demos"])) for name, c in cases.items()}
    context = {"suite_sha256": digest(suite / "suite.json"), "source_splits_sha256": certificate["source_splits_sha256"],
               "evaluation_rules": rules(), "core_code_sha256": certificate["core_code_sha256"], "device": str(device)}
    scores = {"dtw": [], "encoder": []}
    detectors = {"dtw": DTWDetector(), "encoder": EncoderDetector(model, settings, device)}
    if dtw_from is not None:
        prior = json.loads((dtw_from / "config.json").read_text())
        if prior["test_context"] != context:
            raise ValueError("shared test DTW scores describe a different context")
        archive = dtw_from / "scores_dtw.npz"
        if digest(archive) != prior["score_sha256"]["dtw"]:
            raise ValueError("shared test DTW archive changed")
        scores["dtw"] = load_scores(archive)
        del detectors["dtw"]
    for method, detector in detectors.items():
        for case_id, case in cases.items():
            print(f"Test scoring {method}: {case_id}", flush=True)
            for stream in score_pair(detector, case["recordings"], case["demos"], eval_settings[case_id]):
                scores[method].append(dataclasses.replace(stream, video=f"{case_id}/{stream.video}"))
    summary, aggregates, per_case, events, misses, exposure = {}, [], [], [], [], []
    expected = [f"{case_id}/{condition}" for case_id in cases for condition in ("control", "mixed")]
    for method, streams in scores.items():
        if [s.video for s in streams] != expected:
            raise ValueError("test score order differs from suite order")
        summary[method] = {}
        for policy in POLICIES:
            tau = certificate["methods"][method][policy]["threshold"]
            rows = suite_aggregates(method, policy, tau, streams, cases)
            aggregates.extend(rows)
            summary[method][policy] = {"threshold": tau, "aggregates": rows}
            for stream in streams:
                case_id, condition = stream.video.split("/")
                case = cases[case_id]
                common = {"method": method, "policy": policy, "case": case_id, "condition": condition,
                          "ways": case["spec"]["ways"]}
                per_case.append({**common, "threshold": tau, **metrics(evaluate([stream], tau))})
                ev, mi = event_details(stream, tau, case["timeline"][condition], case["manifest"]["streams"][condition])
                events.extend({**common, **row, "condition": condition} for row in ev)
                misses.extend({**common, **row, "condition": condition} for row in mi)
                exposure.extend({**common, **row, "condition": condition} for row in exposure_rows(
                    stream, case["timeline"][condition], case["manifest"]["streams"][condition], ev))
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".test-evaluation-", dir=out.parent) as temporary:
        stage = Path(temporary)
        hashes = {}
        for method, streams in scores.items():
            save_scores(stage / f"scores_{method}.npz", streams)
            hashes[method] = digest(stage / f"scores_{method}.npz")
        config = {"purpose": "held-out test; fixed validation-selected thresholds", "test_context": context,
                  "checkpoint": str(checkpoint), "checkpoint_sha256": digest(checkpoint),
                  "thresholds_sha256": digest(thresholds), "score_sha256": hashes,
                  "threshold_selection_on_test": False, "dtw_from": str(dtw_from) if dtw_from else None,
                  "source_usage": manifest["source_usage"]}
        (stage / "config.json").write_text(json_text(config))
        (stage / "thresholds.json").write_text(json_text(certificate))
        (stage / "summary.json").write_text(json_text(summary))
        for name, rows in (("aggregates.csv", aggregates), ("operating_points.csv", per_case),
                           ("events.csv", events), ("misses.csv", misses), ("exposure.csv", exposure)):
            if rows:
                write_csv(stage / name, rows, list(rows[0]))
        lines = ["Held-out synthetic ASL test evaluation", "", "Thresholds selected on validation and applied unchanged.",
                 "Reported FP/min is the actual test rate; validation budgets are not test guarantees.",
                 "Paired conditions and cross-case source reuse limit independent exposure.", ""]
        for method, policies in summary.items():
            for policy, point in policies.items():
                for row in point["aggregates"]:
                    lines.append(f"{method}/{policy}/{row['group']}/{row['condition']}: "
                                 f"{row['true_positives']} TP, {row['false_positives']} FP, {row['misses']} misses; "
                                 f"recall {row['recall']:.1%}; {row['false_positives_per_minute']:.3f} FP/min; "
                                 f"F1 {row['f1']:.3f}; threshold {point['threshold']:.9g}")
        (stage / "report.txt").write_text("\n".join(lines)+"\n")
        stage.rename(out)
    return summary


def main():
    from gesture.config import ASL_VALIDATION_STREAMS
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="action", required=True)
    export = sub.add_parser("export")
    export.add_argument("--validation-results", type=Path, required=True)
    export.add_argument("--validation-suite", type=Path, default=ASL_VALIDATION_STREAMS)
    test = sub.add_parser("evaluate")
    test.add_argument("--suite", type=Path, required=True)
    test.add_argument("--thresholds", type=Path, required=True)
    test.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    test.add_argument("--dtw-from", type=Path)
    for cmd in (export, test):
        cmd.add_argument("--run", type=Path, required=True)
        cmd.add_argument("--out", type=Path, required=True)
        cmd.add_argument("--source-splits", type=Path, default=ASL_SOURCE_SPLITS)
    args = parser.parse_args()
    if args.action == "export":
        export_thresholds(args.run, args.validation_results, args.out, args.validation_suite, args.source_splits)
    else:
        evaluate_test_suite(args.suite, args.out, args.run, args.thresholds, args.source_splits,
                            device=torch.device(args.device), dtw_from=args.dtw_from)


if __name__ == "__main__":
    main()
