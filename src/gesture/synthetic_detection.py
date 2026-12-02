"""Verify DTW/encoder continuous detection on the paired synthetic validation example.

    .venv/bin/python -m gesture.synthetic_detection \
        --example runs/asl_detection/archive/validation_pilot/val_5way_s0 --run asl_s0 \
        --out runs/asl_detection/archive/validation_pilot/example_detection

CPU inference by default; no training or held-out test evaluation. The encoder checkpoint
is selected by the EXISTING smoothed ASL validation classification rule. Both methods use
the existing defaults: DTW demo duration, encoder 1.25x headroom from its saved settings;
shared score stride, 70% demo presence, 50% recent presence, 0.2s persistence, 0.5s grace.

Each method uses ONE threshold across the two conditions. Thresholds are selected and
reported on this same small example: these are optimistic pipeline diagnostics, not a
performance estimate. Exact finite nearest-score boundaries are swept, including strict-<
boundaries and reject-all. Budget constraints use pooled FP/total minutes, and can differ
by condition. The paired streams repeat the same five target performances; their pooled
two minutes are not two independent minutes of footage. No confidence intervals are given.

Save raw scores for later analysis with no new inference. Re-run with --scores-from <old
output> and a NEW --out; checkpoint, example and scoring-code fingerprints must agree.
"""

import argparse
import csv
import dataclasses
import json
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from gesture.config import ASL_DIR, ASL_SOURCE_SPLITS, FPS, IPN_DIR
from gesture.data.audit import digest, json_text
from gesture.data.recording import load_recording, recording_path
from gesture.data.synthetic import Sources, verify
from gesture.data.synthetic_metadata import case_metadata_paths
from gesture.dtw import DTWDetector, DTWSettings
from gesture.encoder.detector import EncoderDetector
from gesture.encoder.evaluate import checkpoint_path, select_step, write_csv
from gesture.encoder.train import RUNS_DIR, git_state, load_checkpoint
from gesture.evaluation import EvalSettings, ScoredStream, Result, evaluate, match, recent_presence, trigger

CONDITIONS = ("control", "mixed")


def load_example(path: Path, protocol: Path, data_dirs: dict[str, Path]):
    manifest_path, annotations_path = case_metadata_paths(path)
    manifest = json.loads(manifest_path.read_text())
    if manifest["schema_version"] != 1 or manifest["split"] != "val" or manifest["fps"] != FPS:
        raise ValueError("expected a version-1 validation-only example at 30 fps")
    for name, expected in manifest["protocol_sha256"].items():
        if digest(protocol / name) != expected:
            raise ValueError("frozen protocol differs from the example")
    sources = Sources(protocol, data_dirs)
    recordings = {}
    for condition in CONDITIONS:
        if digest(recording_path(condition, "raw", path)) != manifest["output_sha256"][condition]:
            raise ValueError(f"{condition}: generated stream differs from its manifest")
        recordings[condition] = load_recording(condition, "raw", path)
    with annotations_path.open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in ("part", "start", "end", "source_start", "source_end"):
            row[key] = int(row[key])
    timeline = {c: [r for r in rows if r["condition"] == c] for c in CONDITIONS}
    verify(sources, recordings, timeline, manifest)
    demos = {}
    for row in manifest["demonstrations"]:
        rec = load_recording(row["video"], "raw", path / "demos")
        original = sources.get("asl", row["video"])
        if (rec.subject != original.subject or rec.image_size != original.image_size
                or not np.array_equal(rec.landmarks, original.landmarks, equal_nan=True)
                or not np.array_equal(rec.present, original.present)
                or not np.array_equal(rec.bounds, original.bounds)
                or not np.array_equal(rec.labels, original.labels)):
            raise ValueError("saved demonstration differs from its authorized source")
        demos[row["label"]] = (rec, row["start"], row["end"])
    demos = {code: demos[code] for code in manifest["vocabulary"]}
    return manifest, recordings, timeline, demos


def score_pair(detector, recordings, demos, settings):
    accepted = {c: d for c, d in demos.items()
                if d[0].present[d[1]:d[2]].mean() >= settings.min_demo_presence}
    detector.register(accepted)
    gestures = tuple(demos)
    columns = [gestures.index(c) for c in accepted]
    scored = []
    for name in CONDITIONS:
        rec = recordings[name]
        ends = np.arange(settings.score_stride, rec.num_frames + 1, settings.score_stride)
        raw = np.asarray(detector.score(rec, ends), dtype=np.float64)
        if raw.shape != (len(ends), len(accepted)) or not np.isfinite(raw).all() or (raw < 0).any():
            raise ValueError(f"{name}: detector returned invalid distances")
        scores = np.full((len(ends), len(gestures)), np.inf)
        scores[:, columns] = raw
        instances = np.array([(gestures.index(str(c)), int(a), int(b))
                              for c, (a, b) in zip(rec.labels, rec.bounds) if c in gestures], dtype=np.int64).reshape(-1, 3)
        scored.append(ScoredStream(name, "separate_cross_person_demos", gestures, ends, scores, instances,
                                   recent_presence(rec, ends, settings.recent_window_s), rec.num_frames, settings))
    return scored


def save_scores(path, streams):
    metadata, arrays = [], {}
    for i, s in enumerate(streams):
        metadata.append({"video": s.video, "demo_video": s.demo_video, "gestures": s.gestures,
                         "num_frames": s.num_frames, "settings": dataclasses.asdict(s.settings)})
        for key in ("ends", "distances", "instances", "recent_presence"):
            arrays[f"{i}_{key}"] = getattr(s, key)
    np.savez_compressed(path, metadata=np.array(json.dumps(metadata)), **arrays)


def load_scores(path):
    out = []
    with np.load(path, allow_pickle=False) as data:
        for i, meta in enumerate(json.loads(str(data["metadata"]))):
            settings = meta.pop("settings")
            settings["gestures"] = tuple(settings["gestures"])
            meta["gestures"] = tuple(meta["gestures"])
            arrays = {key: data[f"{i}_{key}"] for key in ("ends", "distances", "instances", "recent_presence")}
            out.append(ScoredStream(**meta, **arrays, settings=EvalSettings(**settings)))
    return out


def metrics(result):
    return {"true_positives": result.true_positives, "false_positives": result.false_positives,
            "misses": result.misses, "precision": result.precision, "recall": result.recall,
            "f1": result.f1, "false_positives_per_minute": result.false_positives_per_minute,
            "minutes": result.minutes,
            "timing_median_s": float(np.median(result.timing_s)) if len(result.timing_s) else None}


def evaluate_pooled(streams,tau):
    """Pool the shared evaluator over vocabularies while preserving all other scoring rules."""
    if not streams or len({dataclasses.replace(s.settings,gestures=()) for s in streams}) != 1:
        raise ValueError("pooled streams must share scoring rules except their registered vocabularies")
    groups=defaultdict(list)
    for stream in streams:
        groups[stream.settings].append(stream)
    results=[evaluate(group,tau) for group in groups.values()]
    return Result(sum(r.true_positives for r in results),sum(r.false_positives for r in results),
                  sum(r.misses for r in results),sum(r.minutes for r in results),
                  np.concatenate([r.timing_s for r in results]))


def threshold_sweep(streams,progress=None):
    """Sweep every strict score boundary, using exact trigger intervals when signs occur once.

    Synthetic cases register each sign once. For these cases a trigger at step i exists
    exactly when the threshold is above the largest score in its persistence window and
    at or below the preceding same-class score. Count those intervals rather than rerunning
    the entire stream at every threshold. Repeated instances retain the reference matcher.
    """
    values = np.concatenate([s.distances[s.recent_presence >= s.settings.min_recent_presence].min(-1)
                             for s in streams])
    values = np.unique(values[np.isfinite(values)]).astype(np.float64)
    thresholds = np.unique(np.r_[0., values, np.nextafter(values, np.inf)])
    if all(len(np.unique(s.instances[:,0]))==len(s.instances) and s.settings.persistence_steps>=1 for s in streams):
        return _interval_threshold_sweep(streams,thresholds,progress)
    rows=[]
    for i,t in enumerate(thresholds):
        rows.append({"threshold":float(t),**metrics(evaluate_pooled(streams,float(t)))})
        if progress and ((i+1)%2000==0 or i+1==len(thresholds)):
            progress(f"threshold sweep {i+1}/{len(thresholds)}")
    return rows


def _interval_threshold_sweep(streams, thresholds, progress):
    """Exact single-instance sweep, including earliest-hit timing and nonmonotone triggers."""
    initial = evaluate_pooled(streams, float(thresholds[0]))  # Validate shared scoring rules.
    total_instances = sum(len(s.instances) for s in streams)
    deltas = np.zeros(len(thresholds)+1, dtype=np.int64)
    # One row per target. Inf means no correct trigger at that threshold.
    timings = np.full((total_instances,len(thresholds)),np.inf)
    target_index = 0
    for s in streams:
        n,p = len(s.ends),s.settings.persistence_steps
        closest = s.distances.argmin(axis=1)
        nearest = s.distances[np.arange(n),closest].astype(np.float64)
        nearest = np.where(s.recent_presence>=s.settings.min_recent_presence,nearest,np.inf)
        if n<p:
            target_index += len(s.instances)
            continue
        ends = np.arange(p-1,n)
        lower = np.lib.stride_tricks.sliding_window_view(nearest,p).max(axis=1)
        classes = np.lib.stride_tricks.sliding_window_view(closest,p)
        same_class = (classes==closest[ends,None]).all(axis=1)
        previous = ends-p
        upper = np.full(len(ends),np.inf)
        has_previous = previous>=0
        indices = np.flatnonzero(has_previous)
        same_previous = indices[closest[previous[indices]]==closest[ends[indices]]]
        upper[same_previous] = nearest[previous[same_previous]]
        valid = same_class & np.isfinite(lower) & (lower<upper)
        frames,gestures = s.ends[ends[valid]]-1,closest[ends[valid]]
        starts = np.searchsorted(thresholds,lower[valid],side="right")
        stops = np.searchsorted(thresholds,upper[valid],side="right")
        np.add.at(deltas,starts,1)
        np.add.at(deltas,stops,-1)
        for gesture,a,b in s.instances:
            matching = (gestures==gesture) & (frames>=a) & (frames<b+s.settings.grace_frames)
            row = timings[target_index]
            for frame,start,stop in zip(frames[matching],starts[matching],stops[matching]):
                # The first chronological trigger claims the only instance of this sign.
                np.minimum(row[start:stop],(int(frame)-(int(b)-1))/FPS,out=row[start:stop])
            target_index += 1
    tp = np.isfinite(timings).sum(axis=0)
    fp = np.cumsum(deltas[:-1])-tp
    if (fp<0).any():
        raise AssertionError("interval sweep counted more hits than triggers")
    medians = np.full(len(thresholds),np.nan)
    # Bound the median's temporary memory while retaining exact pooled event timing.
    for start in range(0,len(thresholds),2048):
        stop = min(start+2048,len(thresholds))
        has_hits = tp[start:stop]>0
        if has_hits.any():
            block = timings[:,start:stop][:,has_hits].copy()
            block[~np.isfinite(block)] = np.nan
            medians[start:stop][has_hits] = np.nanmedian(block,axis=0)
    rows = []
    for i,tau in enumerate(thresholds):
        hits,false = int(tp[i]),int(fp[i])
        misses = total_instances-hits
        rows.append({"threshold":float(tau),"true_positives":hits,"false_positives":false,
                     "misses":misses,"precision":hits/max(hits+false,1),
                     "recall":hits/max(total_instances,1),"f1":2*hits/max(2*hits+false+misses,1),
                     "false_positives_per_minute":false/initial.minutes,"minutes":initial.minutes,
                     "timing_median_s":float(medians[i]) if hits else None})
    # Keep the shared evaluator authoritative at every selected operating point.
    for tau in set(select_operating_points(rows,(.1,.5,1.)).values()):
        row = next(r for r in rows if r["threshold"]==tau)
        if {k:v for k,v in row.items() if k!="threshold"} != metrics(evaluate_pooled(streams,tau)):
            raise AssertionError("interval sweep disagrees with the shared evaluator")
    if progress:
        progress(f"exact interval sweep {len(thresholds)}/{len(thresholds)}")
    return rows


def select_operating_points(sweep, budgets):
    best = max(sweep, key=lambda row: (row["f1"], -row["threshold"]))
    points = {"max_f1": best["threshold"]}
    for budget in budgets:
        if not np.isfinite(budget) or budget < 0:
            raise ValueError("false-positive budgets must be finite and nonnegative")
        allowed = [r for r in sweep if r["false_positives_per_minute"] <= budget]
        row = max(allowed, key=lambda r: (r["recall"], -r["false_positives_per_minute"], -r["threshold"]))
        points[f"budget_{budget:g}"] = row["threshold"]
    return points


def event_details(stream, tau, timeline, parts, join_window_s=.5):
    """Trace the existing trigger/match rule and assert exact parity with shared scoring.

    FP reason and actual activity are separate. near_join is an overlapping context flag,
    not another mutually exclusive FP category, and does not establish a causal join effect.
    """
    s = stream
    eligible = s.recent_presence >= s.settings.min_recent_presence
    scores = np.where(eligible[:, None], s.distances, np.inf)
    detections = trigger(s.ends, scores, np.full(len(s.gestures), tau), s.settings.persistence_steps)
    claimed = np.zeros(len(s.instances), bool)
    joins = [p["start"] for p in parts if p["start"]]
    events, timing = [], []
    for det in detections:
        k, frame = det.gesture, det.frame
        same_window = ((s.instances[:, 0] == k) & (s.instances[:, 1] <= frame)
                       & (frame < s.instances[:, 2] + s.settings.grace_frames))
        candidates = np.flatnonzero(same_window & ~claimed)
        instance, delay = None, None
        if len(candidates):
            instance = int(candidates[np.argmin(s.instances[candidates, 1])])
            claimed[instance] = True
            delay = (frame - (int(s.instances[instance, 2]) - 1)) / FPS
            timing.append(delay)
            outcome, reason = "tp", "correct"
        else:
            outcome = "fp"
            if (same_window & claimed).any():
                reason = "duplicate"
            elif ((s.instances[:, 1] <= frame) & (frame < s.instances[:, 2])).any():
                reason = "wrong_class"
            else:
                reason = "background"
        actual = next(r for r in timeline if r["start"] <= frame < r["end"])
        join_distance = min((abs(frame-j) for j in joins), default=s.num_frames) / FPS
        events.append({"condition": s.video, "frame": frame, "seconds": frame/FPS,
                       "predicted": s.gestures[k], "outcome": outcome, "reason": reason,
                       "matched_instance": instance, "timing_s": delay,
                       "actual_activity": actual["activity"], "actual_label": actual["label"],
                       "tp_during_other_target": outcome == "tp" and actual["activity"] == "target" and actual["label"] != s.gestures[k],
                       "near_join": join_distance <= join_window_s, "nearest_join_s": join_distance})
    misses = []
    for i in np.flatnonzero(~claimed):
        k, a, b = map(int, s.instances[i])
        in_window = (s.ends-1 >= a) & (s.ends-1 < b+s.settings.grace_frames)
        count = int((eligible & in_window).sum())
        misses.append({"condition": s.video, "gesture": s.gestures[k], "instance": int(i),
                       "start": a, "end": b, "eligible_scoring_steps_with_grace": count,
                       "reason": "no_hand_eligible_steps" if not count else "no_correct_unclaimed_persistent_trigger"})
    expected = evaluate([s], tau)
    actual_counts = (sum(e["outcome"] == "tp" for e in events), sum(e["outcome"] == "fp" for e in events), len(misses))
    if actual_counts != (expected.true_positives, expected.false_positives, expected.misses):
        raise AssertionError("event attribution disagrees with shared evaluator")
    np.testing.assert_allclose(timing, expected.timing_s, atol=0, rtol=0)
    reference = match(detections, s.instances, s.settings.grace_frames)
    if actual_counts != reference[:3]:
        raise AssertionError("event attribution disagrees with shared matching")
    return events, misses


def exposure_rows(stream, timeline, parts, events):
    out = []
    for activity in ("target", "nog", "distractor", "idle"):
        frames = sum(r["end"]-r["start"] for r in timeline if r["activity"] == activity)
        count = sum(e["outcome"] == "fp" and e["actual_activity"] == activity for e in events)
        out.append({"condition": stream.video, "activity": activity, "seconds": frames/FPS,
                    "false_positives": count, "fp_per_activity_minute": count/(frames/FPS/60) if frames else None})
    near = np.zeros(stream.num_frames, bool)
    radius = round(.5*FPS)
    for p in parts:
        if p["start"]:
            j = p["start"]
            near[max(0,j-radius):min(len(near),j+radius+1)] = True
    frames = int(near.sum())
    count = sum(e["outcome"] == "fp" and e["near_join"] for e in events)
    out.append({"condition": stream.video, "activity": "near_join_overlaps_above", "seconds": frames/FPS,
                "false_positives": count, "fp_per_activity_minute": count/(frames/FPS/60) if frames else None})
    return out


def scoring_code():
    root = Path(__file__).parent
    return {p: digest(root/p) for p in ("synthetic_detection.py", "data/synthetic_metadata.py", "evaluation.py", "dtw.py",
                                       "data/features.py", "encoder/detector.py", "encoder/inputs.py",
                                       "encoder/models/conv.py", "encoder/models/blocks.py",
                                       "encoder/models/dual_shape.py", "encoder/train.py", "encoder/settings.py")}


def evaluate_example(example: Path, out: Path, run: Path, protocol: Path = ASL_SOURCE_SPLITS,
                     step: int | None = None, device: torch.device = torch.device("cpu"),
                     data_dirs=None, scores_from: Path | None = None, budgets=(.1, .5, 1.)):
    if out.exists():
        raise FileExistsError(f"{out} already exists; choose a new output directory")
    dirs = data_dirs or {"asl": ASL_DIR, "ipn": IPN_DIR}
    manifest, recordings, timeline, demos = load_example(example, protocol, dirs)
    settings = EvalSettings(gestures=tuple(demos))
    checkpoint = checkpoint_path(run, step)
    model, encoder_settings = load_checkpoint(checkpoint, device)
    if encoder_settings.asl_split != "signers" or set(encoder_settings.train_gestures) & set(demos):
        raise ValueError("checkpoint must use the signer split and unseen registered signs")
    if encoder_settings.asl_trim is not None:
        raise ValueError("this first example uses original untrimmed sign boundaries; choose an untrimmed checkpoint")
    if encoder_settings.max_window_s > manifest["settings"]["replacement_margin_s"]:
        raise ValueError("encoder window exceeds the paired example's replacement isolation margin")
    if not encoder_settings.featurizer.uses_seconds:
        raise ValueError("this example currently verifies the window-based encoder; TCN needs its full history margin")
    manifest_path, annotations_path = case_metadata_paths(example)
    key = {"case_manifest_sha256": digest(manifest_path), "stream_annotations_sha256": digest(annotations_path),
           "checkpoint_sha256": digest(checkpoint), "evaluation_settings": dataclasses.asdict(settings),
           "scoring_code_sha256": scoring_code(), "device": str(device)}
    # Normalize JSON tuples so in-memory and loaded cache keys compare exactly.
    key = json.loads(json.dumps(key))
    dtw_settings = DTWSettings()
    if scores_from is None:
        methods = {"dtw": DTWDetector(dtw_settings), "encoder": EncoderDetector(model, encoder_settings, device)}
        scores = {}
        for name, detector in methods.items():
            print(f"Scoring {name} on both validation streams", flush=True)
            scores[name] = score_pair(detector, recordings, demos, settings)
    else:
        prior = json.loads((scores_from/"config.json").read_text())
        if prior["cache_key"] != key:
            raise ValueError("cached scores differ in example, checkpoint, settings, scoring code or device")
        scores = {}
        for name in ("dtw", "encoder"):
            path = scores_from/f"scores_{name}.npz"
            if digest(path) != prior["score_sha256"][name]:
                raise ValueError("cached score file differs from its recorded hash")
            scores[name] = load_scores(path)
    config = {"purpose": "same-example validation pipeline diagnostics; optimistic, not a performance estimate",
              "cache_key": key, "git": git_state(), "example": str(example), "checkpoint": str(checkpoint),
              "checkpoint_selection": "given" if step is not None else "existing smoothed ASL validation classification rule",
              "checkpoint_step": int(checkpoint.stem.split("_")[1]),
              "checkpoint_selection_smoothed_accuracy": select_step(run)[1] if step is None else None,
              "encoder_settings": dataclasses.asdict(encoder_settings), "dtw_settings": dataclasses.asdict(dtw_settings),
              "dtw_window_rule": "demo duration, cap 3s", "encoder_window_rule": "saved headroom x demo duration, saved cap",
              "threshold_selection": "exact nearest-score boundaries; same pooled pair selects and reports thresholds",
              "budget_rule": "maximize pooled recall within pooled FP/min budget; tie: fewer FP then lower threshold",
              "budget_values": list(budgets), "calibration": "none", "near_join_window_s": .5,
              "scores_from": str(scores_from) if scores_from else None,
              "limitations": ["five unique target performances, each repeated across the paired conditions",
                              "two evaluated minutes share source footage and are not independent exposure",
                              "one FP is 1 FP/min per condition or 0.5 FP/min pooled; low budgets are unresolved",
                              "thresholds are tuned on the same example being described",
                              "near-join flags are descriptive and do not prove joins caused an error",
                              "current baseline methods use their existing, different window-length rules"]}
    operating, events, misses, exposure, summaries, sweeps, points = [], [], [], [], {}, {}, {}
    for method, streams in scores.items():
        if tuple(s.video for s in streams) != CONDITIONS or any(s.settings != settings for s in streams):
            raise ValueError("cached score conditions or settings differ from example")
        sweeps[method] = threshold_sweep(streams)
        points[method] = select_operating_points(sweeps[method], budgets)
        summaries[method] = {}
        for policy, tau in points[method].items():
            summaries[method][policy] = {"threshold": tau, "pooled": metrics(evaluate(streams,tau)), "conditions": {}}
            for s in streams:
                result = metrics(evaluate([s], tau))
                summaries[method][policy]["conditions"][s.video] = result
                operating.append({"method": method, "policy": policy, "condition": s.video, "threshold": tau, **result})
                ev, mi = event_details(s,tau,timeline[s.video],manifest["streams"][s.video])
                events += [{"method":method,"policy":policy,**r} for r in ev]
                misses += [{"method":method,"policy":policy,**r} for r in mi]
                exposure += [{"method":method,"policy":policy,**r} for r in exposure_rows(s,timeline[s.video],manifest["streams"][s.video],ev)]
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".detection-", dir=out.parent) as temporary:
        stage = Path(temporary)
        config["score_sha256"] = {}
        for name, streams in scores.items():
            path = stage/f"scores_{name}.npz"
            save_scores(path, streams)
            restored = load_scores(path)
            for before, after in zip(streams, restored):
                np.testing.assert_array_equal(before.distances, after.distances)
                if metrics(evaluate([before],points[name]["max_f1"])) != metrics(evaluate([after],points[name]["max_f1"])):
                    raise AssertionError("cached-score reload changed metrics")
            config["score_sha256"][name] = digest(path)
            write_csv(stage/f"threshold_sweep_{name}.csv", sweeps[name], list(sweeps[name][0]))
        (stage/"config.json").write_text(json_text(config))
        (stage/"summary.json").write_text(json_text(summaries))
        write_csv(stage/"operating_points.csv", operating, list(operating[0]))
        for name, rows, fields in (
            ("events.csv",events,("method","policy","condition","frame","seconds","predicted","outcome","reason","matched_instance","timing_s","actual_activity","actual_label","tp_during_other_target","near_join","nearest_join_s")),
            ("misses.csv",misses,("method","policy","condition","gesture","instance","start","end","eligible_scoring_steps_with_grace","reason")),
            ("exposure.csv",exposure,("method","policy","condition","activity","seconds","false_positives","fp_per_activity_minute"))):
            write_csv(stage/name,rows,fields)
        write_report(stage,config,summaries,events)
        try:
            from gesture.synthetic_detection_plot import plot_diagnostics
            plot_diagnostics(stage,scores,points,timeline,manifest,events)
        except ImportError:
            with (stage/"report.txt").open("a") as f:
                f.write("\nPlot omitted: install the project development dependencies for Matplotlib.\n")
        if out.exists():
            raise FileExistsError(out)
        stage.rename(out)
    return summaries


def write_report(out, config, summary, events):
    lines = ["Synthetic ASL detection: pipeline diagnostics", "", config["purpose"],
             f"Encoder checkpoint: {config['checkpoint']}",
             "Same threshold per method across control and mixed; existing shared presence/trigger/match rules.",
             "0.2s persistence (3 steps at 15Hz); 0.5s end grace. No score calibration.", ""]
    for method, policies in summary.items():
        lines.append(method.upper())
        for policy, selected in policies.items():
            lines.append(f"  {policy}: threshold {selected['threshold']:.9g}")
            for condition, r in selected["conditions"].items():
                fp = [e for e in events if e["method"]==method and e["policy"]==policy and e["condition"]==condition and e["outcome"]=="fp"]
                lines.append(f"    {condition}: {r['true_positives']} TP / {r['false_positives']} FP / {r['misses']} misses; "
                             f"recall {r['recall']:.0%}; F1 {r['f1']:.3f}; {r['false_positives_per_minute']:.2f} FP/min")
                lines.append(f"      FP activity: {dict(Counter(e['actual_activity'] for e in fp))}; "
                             f"reasons: {dict(Counter(e['reason'] for e in fp))}; "
                             f"near joins: {sum(e['near_join'] for e in fp)} (overlapping flag)")
                late = [e for e in events if e["method"]==method and e["policy"]==policy and e["condition"]==condition and e["tp_during_other_target"]]
                if late:
                    lines.append("      Grace-period TP during the next target: " + ", ".join(
                        f"{e['predicted']} at {e['seconds']:.3f}s during {e['actual_label']}" for e in late))
        lines.append("")
    lines += ["Limitations", *[f"  {s}" for s in config["limitations"]], "", "Files",
              "  scores_*.npz: reusable distances, presence, target instances and scoring frames; no pickle",
              "  threshold_sweep_*.csv: exact threshold sweep on this example",
              "  operating_points.csv: per-condition results at each shared threshold",
              "  events.csv: every detection, matched target, FP reason, actual activity and nearest join",
              "  misses.csv: missed target instances and hand-eligible scoring-step counts",
              "  exposure.csv: activity-specific duration/FP rates and overlapping near-join exposure",
              "  config.json: checkpoint/example/code hashes and all rules; summary.json: structured results"]
    lines += ["  diagnostics.png: distance traces, targets, distractors, presence gates, joins and max-F1 detections",
              "", "The 0.5s grace can overlap the next target after a 0.3s gap. Such true positives are explicitly",
              "flagged in events.csv as tp_during_other_target; the existing matching rule is unchanged."]
    (out/"report.txt").write_text("\n".join(lines)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--example",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--run",default="asl_s0")
    parser.add_argument("--step",type=int)
    parser.add_argument("--source-splits","--protocol",dest="protocol",type=Path,default=ASL_SOURCE_SPLITS,
                        help="frozen source assignments and audit directory")
    parser.add_argument("--data-dir",type=Path)
    parser.add_argument("--device",choices=("cpu","mps"),default="cpu")
    parser.add_argument("--scores-from",type=Path)
    parser.add_argument("--fp-budgets",type=float,nargs="+",default=[.1,.5,1.])
    args=parser.parse_args()
    dirs={d:args.data_dir/d for d in ("asl","ipn")} if args.data_dir else None
    try:
        evaluate_example(args.example,args.out,RUNS_DIR/args.run,args.protocol,args.step,torch.device(args.device),
                         dirs,args.scores_from,tuple(args.fp_budgets))
    except (OSError,ValueError,KeyError) as exc:
        parser.exit(1,f"synthetic detection failed: {exc}\n")
    print(f"Saved {args.out}/report.txt")


if __name__ == "__main__":
    main()
