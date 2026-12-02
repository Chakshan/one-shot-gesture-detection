"""Audit the inputs and freeze splits for the synthetic ASL detection benchmark.

Run from the repository root::

    .venv/bin/python -m gesture.data.audit --out benchmarks/asl_detection/source_splits

Reads every indexed raw ASL/IPN Recording; never edits source data. Outputs splits.json,
recordings.csv, segments.csv, audit.json and report.txt. Repeating the command checks that
ALL output bytes still agree, refusing to replace an existing, different audit. Use a new
output directory to review changed inputs or rules. An unsuccessful audit writes diagnostics
but no split manifest and exits nonzero. No model inference or training is performed.

ASL evaluation stream instances are retained regardless of tracking quality. Support eligibility
and training-query eligibility are reported separately. NOG window counts are candidate end
positions, not independent samples; hand-presence checks on a future assembled stream must be
recomputed in stream context. Only NOG segment ranges, never full IPN videos, are authorized as
background by the manifest.
"""

import argparse
import csv
import hashlib
import io
import json
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from gesture.config import ASL_DIR, FPS, IPN_DIR, REPO_ROOT
from gesture.data.datasets import ASL, IPN
from gesture.data.recording import list_videos, load_recording, recording_path, video_index_path
from gesture.encoder.presets import ASL_POOL_SEED, ASL_POOL_SIZE, PRESETS, asl_family
from gesture.evaluation import EvalSettings, recent_presence

SPLITS = ("train", "val", "test")
WINDOW_SECONDS = (0.5, 1.0, 2.0, 3.0)
RECORDING_FIELDS = ("dataset", "video", "subject", "index_split", "protocol_split", "role",
                    "path", "sha256", "num_frames", "hand_frames", "seconds", "status")
SEGMENT_FIELDS = ("dataset", "video", "subject", "split", "label", "start", "end", "frames",
                  "hand_frames", "presence", "support_eligible", "recent_presence_at_end",
                  "training_query_eligible")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def json_text(value) -> str:
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"


def check_disjoint(groups: dict[str, list[str]], what: str) -> None:
    for a, b in combinations(SPLITS, 2):
        overlap = set(groups[a]) & set(groups[b])
        if overlap:
            raise ValueError(f"{what} overlap between {a} and {b}: {sorted(overlap)[:5]}")


def index_assignments(videos, dataset: str, seed: int, validation_subjects: int):
    names = [v.video for v in videos]
    if len(set(names)) != len(names):
        raise ValueError(f"{dataset}: duplicate recording names in video index")
    people = {s: sorted({v.subject for v in videos if v.split == s}) for s in SPLITS}
    if any(not v.subject or v.num_frames < 1 or Path(v.video).name != v.video
           or "\\" in v.video or v.video in (".", "..") for v in videos):
        raise ValueError(f"{dataset}: empty subject, unsafe recording name or nonpositive frame count")
    if any(v.split not in SPLITS for v in videos):
        raise ValueError(f"{dataset}: unknown index split")
    check_disjoint(people, f"{dataset} indexed subjects")
    if dataset == "ipn":
        if people["val"]:
            raise ValueError("IPN index already has validation subjects; expected original train/test index")
        if not 0 < validation_subjects < len(people["train"]):
            raise ValueError("IPN validation subject count must leave nonempty train and validation groups")
        chosen = np.random.default_rng(seed).choice(people["train"], validation_subjects, replace=False)
        people["val"] = sorted(chosen.tolist())
        people["train"] = sorted(set(people["train"]) - set(people["val"]))
    if not all(people.values()):
        raise ValueError(f"{dataset}: each protocol split needs at least one subject")
    check_disjoint(people, f"{dataset} protocol subjects")
    split_of = {p: s for s in SPLITS for p in people[s]}
    return people, {v.video: split_of[v.subject] for v in videos}


def nog_windows(rec, start: int, end: int, settings: EvalSettings) -> dict:
    """Counts at native-frame resolution; full input window must stay inside this NOG segment.

    training_rule reproduces the current sampler, whose recent-presence lookback may extend
    before a short input window. self_contained additionally keeps that lookback inside NOG.
    """
    out = {}
    for seconds in WINDOW_SECONDS:
        span = round(seconds * FPS)
        ends = np.arange(start + span, end + 1)
        presence = recent_presence(rec, ends, settings.recent_window_s)
        valid = presence >= settings.min_recent_presence
        inside = ends - round(settings.recent_window_s * FPS) >= start
        out[str(seconds)] = {"candidate_ends": len(ends), "training_rule_eligible_ends": int(valid.sum()),
                             "self_contained_eligible_ends": int((valid & inside).sum())}
    return out


def asl_coverage(segments: list[dict], signs: list[str], include_pair_signs: bool = True) -> dict:
    by_sign = {code: [] for code in signs}
    for row in segments:
        by_sign[row["label"]].append(row)
    per_sign, demo_signs, stream_signs = {}, defaultdict(set), defaultdict(set)
    for code, instances in by_sign.items():
        supports = [r for r in instances if r["support_eligible"]]
        queries = [r for r in instances if r["training_query_eligible"]]
        cross_pairs = sum(a["subject"] != b["subject"] for a in supports for b in instances)
        query_pairs = sum(a["subject"] != b["subject"] for a in supports for b in queries)
        same_pairs = sum(a["subject"] == b["subject"] and a["video"] != b["video"]
                         for a in supports for b in instances)
        supported_people = {r["subject"] for r in supports}
        per_sign[code] = {
            "stream_instances_retained": len(instances), "eligible_demonstrations": len(supports),
            "training_query_eligible_instances": len(queries),
            "stream_instances_with_cross_person_demo": sum(bool(supported_people - {r["subject"]})
                                                           for r in instances),
            "ordered_cross_person_demo_stream_pairs": cross_pairs,
            "ordered_cross_person_demo_training_query_pairs": query_pairs,
            "ordered_same_person_pairs_distinct_recordings": same_pairs,
        }
        for row in supports:
            demo_signs[row["subject"]].add(code)
        for row in instances:
            stream_signs[row["subject"]].add(code)
    # A pair denotes one demonstration signer and one DIFFERENT stream signer. No query
    # tracking filter is applied here; lower-quality stream performances remain part of the task.
    pairs = [{"demo_subject": a, "stream_subject": b,
              "signs": sorted(demo_signs[a] & stream_signs[b]),
              "available_stream_signs": len(stream_signs[b])}
             for a in sorted(demo_signs) for b in sorted(stream_signs) if a != b]
    ways = {str(n): {
        "signer_pairs_with_target_vocabulary": sum(len(p["signs"]) >= n for p in pairs),
        "signer_pairs_with_target_vocabulary_and_distractors": sum(
            len(p["signs"]) >= n and p["available_stream_signs"] > n for p in pairs),
    } for n in (5, 10)}
    for pair in pairs:
        pair["common_sign_count"] = len(pair["signs"])
        if not include_pair_signs:
            del pair["signs"]
    return {"per_sign": per_sign, "cross_person_signer_pairs": pairs, "vocabulary_feasibility": ways,
            "signs_without_cross_person_support": [c for c, d in per_sign.items()
                                                     if not d["ordered_cross_person_demo_stream_pairs"]],
            "signs_missing_source_instances": [c for c, d in per_sign.items()
                                                if not d["stream_instances_retained"]]}


def checkpoint_exposure(runs_dir: Path, validation_people: list[str], original_train: list[str], pools) -> list[dict]:
    out = []
    for name in ("asl_s0", "asl_bg0.1_s0", "asl_bg0.3_s0", "asl_bg1_s0"):
        path = runs_dir / name / "settings.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        settings, training = data["settings"], data["train_settings"]
        weight = training["background_weight"]
        configured = settings.get("background_subjects")
        used = (original_train if configured is None else configured) if weight > 0 else []
        overlap = sorted(set(used) & set(validation_people))
        out.append({"run": name, "settings_sha256": digest(path), "background_weight": weight,
                    "model_type": data["model_type"], "seed": training["seed"],
                    "git": data.get("git"), "background_validation_subject_overlap": overlap,
                    "asl_evaluation_sign_overlap": sorted(set(settings["train_gestures"])
                                                            & (set(pools["val"]) | set(pools["test"]))),
                    "background_exposure_evidence": "inferred from saved settings and the unrestricted legacy "
                    "sampler; source membership was not saved" if configured is None and weight > 0
                    else "explicit background_subjects" if weight > 0 else "background loss disabled",
                    "use": "pipeline development only; retrain with frozen background split" if overlap
                    else "no background-loss exposure to validation subjects indicated"})
    return out


@dataclass
class Audit:
    manifest: dict | None
    recordings: list[dict]
    segments: list[dict]
    report: dict


def audit(data_dirs: dict[str, Path], seed: int = 0, validation_subjects: int = 7,
          runs_dir: Path = REPO_ROOT / "runs", pools: dict[str, list[str]] | None = None,
          progress=None) -> Audit:
    """Full read-only audit. ``pools`` and ``data_dirs`` allow realistic small test fixtures."""
    settings = EvalSettings()
    pools = {s: sorted(PRESETS[f"asl_{s}"]) for s in SPLITS} if pools is None else {
        s: sorted(pools[s]) for s in SPLITS}
    errors, recordings, segments = [], [], []
    for group in pools.values():
        if not group or len(set(group)) != len(group) or not set(group) <= (set(ASL.classes) - {"A00"}):
            raise ValueError("ASL pools must contain unique, known sign codes")
    check_disjoint(pools, "ASL sign")
    check_disjoint({s: [asl_family(c) for c in pools[s]] for s in SPLITS}, "ASL sign family")
    if any(len(set(map(asl_family, pools[s]))) != len(pools[s]) for s in ("val", "test")):
        raise ValueError("ASL evaluation pool contains multiple variants of a sign family")
    indexes = {d: sorted(list_videos(data_dirs[d]), key=lambda v: v.video) for d in ("asl", "ipn")}
    manifest = {"schema_version": 1, "protocol": "asl_synthetic_v1", "source": "raw", "fps": FPS,
                "seed": seed, "ipn_validation_subject_count": validation_subjects,
                "asl_pool_seed": ASL_POOL_SEED, "asl_pool_size": ASL_POOL_SIZE,
                "rules": {"min_demo_presence": settings.min_demo_presence,
                          "min_recent_presence": settings.min_recent_presence,
                          "recent_window_s": settings.recent_window_s,
                          "stream_quality_filter": "none; retain all assigned ASL instances",
                          "asl_assignment": "index signer split AND matching sign pool; all other clips excluded",
                          "ipn_assignment": "subject split; only listed NOG ranges may supply background"}}
    summary = {}
    for dataset in ("asl", "ipn"):
        people, assigned = index_assignments(indexes[dataset], dataset, seed, validation_subjects)
        entry = {"subjects": people, "recordings": {s: [] for s in SPLITS},
                 "index_sha256": digest(video_index_path(data_dirs[dataset]))}
        if dataset == "asl":
            entry["gestures"] = pools
        else:
            entry["nog_segments"] = {}
        manifest[dataset] = entry
        stats = {s: {"indexed_recordings": 0, "valid_recordings": 0, "assigned_recordings": 0,
                     "outside_pool_recordings": 0, "source_frames": 0, "source_hand_frames": 0,
                     "assigned_frames": 0, "assigned_hand_frames": 0, "nog_segments": 0,
                     "nog_frames": 0, "nog_hand_frames": 0,
                     "nog_window_ends": {str(t): {"candidate_ends": 0, "training_rule_eligible_ends": 0,
                                                   "self_contained_eligible_ends": 0} for t in WINDOW_SECONDS}}
                 for s in SPLITS}
        hashes = {}
        for k, video in enumerate(indexes[dataset]):
            split = assigned[video.video]
            st = stats[split]
            st["indexed_recordings"] += 1
            row = {"dataset": dataset, "video": video.video, "subject": video.subject,
                   "index_split": video.split, "protocol_split": split, "role": "invalid",
                   "path": f"processed/raw/{video.video}.npz", "sha256": "", "num_frames": video.num_frames,
                   "hand_frames": "", "seconds": video.num_frames / FPS, "status": "invalid"}
            recordings.append(row)
            try:
                path = recording_path(video.video, "raw", data_dirs[dataset])
                row["sha256"] = digest(path)
                rec = load_recording(video.video, "raw", data_dirs[dataset])
                if rec.subject != video.subject or rec.num_frames != video.num_frames:
                    raise ValueError("recording subject/frame count disagrees with index")
                if not np.isfinite(rec.landmarks[rec.present]).all():
                    raise ValueError("nonfinite coordinates in present frames")
                if not len(rec.bounds) or (rec.bounds[:, 1] <= rec.bounds[:, 0]).any():
                    raise ValueError("missing or empty annotated segments")
                known = ASL.classes if dataset == "asl" else IPN.classes
                if not set(rec.labels) <= set(known):
                    raise ValueError("unknown segment labels")
                if dataset == "asl":
                    signs = [str(c) for c in rec.labels if c != "A00"]
                    if len(signs) != 1:
                        raise ValueError("ASL source clip must contain exactly one sign segment")
                    include = signs[0] in pools[split]
                    row["role"] = "asl_sign" if include else "outside_sign_pool"
                else:
                    include = bool((rec.labels == "NOG").any())
                    row["role"] = "nog_source" if include else "no_nog_segments"
                row.update(status="ok", hand_frames=int(rec.present.sum()))
                st["valid_recordings"] += 1
                st["source_frames"] += rec.num_frames
                st["source_hand_frames"] += int(rec.present.sum())
                if include:
                    entry["recordings"][split].append(video.video)
                    hashes.setdefault(row["sha256"], set()).add(split)
                    st["assigned_recordings"] += 1
                    st["assigned_frames"] += rec.num_frames
                    st["assigned_hand_frames"] += int(rec.present.sum())
                elif dataset == "asl":
                    st["outside_pool_recordings"] += 1
                for label, (a, b) in zip(rec.labels, rec.bounds):
                    a, b, label = int(a), int(b), str(label)
                    if not include or (dataset == "asl" and label == "A00") or (dataset == "ipn" and label != "NOG"):
                        continue
                    hand = int(rec.present[a:b].sum())
                    recent = float(recent_presence(rec, np.array([b]), settings.recent_window_s)[0])
                    segments.append({"dataset": dataset, "video": rec.video, "subject": rec.subject,
                                     "split": split, "label": label, "start": a, "end": b, "frames": b - a,
                                     "hand_frames": hand, "presence": hand / (b - a),
                                     "support_eligible": hand / (b - a) >= settings.min_demo_presence if dataset == "asl" else "",
                                     "recent_presence_at_end": recent,
                                     "training_query_eligible": recent >= settings.min_recent_presence if dataset == "asl" else ""})
                    if dataset == "ipn":
                        entry["nog_segments"].setdefault(rec.video, []).append([a, b])
                        st["nog_segments"] += 1
                        st["nog_frames"] += b - a
                        st["nog_hand_frames"] += hand
                        for seconds, counts in nog_windows(rec, a, b, settings).items():
                            for key, value in counts.items():
                                st["nog_window_ends"][seconds][key] += value
            except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
                errors.append({"dataset": dataset, "video": video.video,
                               "error": f"{type(exc).__name__}: {exc}"})
            if progress and ((k + 1) % 5000 == 0 or k + 1 == len(indexes[dataset])):
                progress(f"{dataset}: checked {k + 1}/{len(indexes[dataset])} recordings")
        for value in hashes.values():
            if len(value) > 1:
                errors.append({"dataset": dataset, "error": "identical source file assigned to multiple splits"})
        check_disjoint(entry["recordings"], f"{dataset} assigned source recording")
        fingerprint = hashlib.sha256()
        for row in recordings:
            if row["dataset"] == dataset:
                fingerprint.update(f"{row['video']}\0{row['sha256']}\n".encode())
        entry["recordings_sha256"] = fingerprint.hexdigest()
        for split, st in stats.items():
            st["subjects"] = len(people[split])
            if not st["assigned_recordings"]:
                errors.append({"dataset": dataset, "split": split, "error": "no assigned recordings"})
            if dataset == "asl":
                selected = [r for r in segments if r["dataset"] == "asl" and r["split"] == split]
                st["gesture_frames"] = sum(r["frames"] for r in selected)
                st["gesture_hand_frames"] = sum(r["hand_frames"] for r in selected)
                st["coverage"] = asl_coverage(selected, pools[split], include_pair_signs=split != "train")
            elif not st["nog_window_ends"]["3.0"]["self_contained_eligible_ends"]:
                errors.append({"dataset": dataset, "split": split,
                               "error": "no self-contained, hand-eligible 3-second NOG windows"})
        summary[dataset] = stats
    feasibility = {s: summary["asl"][s]["coverage"]["vocabulary_feasibility"] for s in ("val", "test")}
    feasible = all(feasibility[s][str(n)]["signer_pairs_with_target_vocabulary_and_distractors"] > 0
                   for s in ("val", "test") for n in (5, 10))
    # Fingerprint the rules actually executed, not a possibly dirty git commit alone.
    code_paths = ("data/audit.py", "data/recording.py", "encoder/presets.py", "evaluation.py", "config.py")
    code_hashes = {p: digest(Path(__file__).parents[1] / p) for p in code_paths}
    report = {"schema_version": 1, "integrity_passed": not errors, "benchmark_feasible": feasible,
              "ready": not errors and feasible, "errors": errors, "datasets": summary,
              "code_sha256": code_hashes,
              "existing_checkpoint_exposure": checkpoint_exposure(
                  runs_dir, manifest["ipn"]["subjects"]["val"],
                  sorted({v.subject for v in indexes["ipn"] if v.split == "train"}), pools),
              "limitations": [
                  "Tracking presence does not verify hand identity or landmark accuracy.",
                  "No ASL stream instances are removed for low tracking presence; eligibility flags are diagnostics.",
                  "ASL sign boundaries follow first/last detected hand, not manually annotated action timing.",
                  "NOG durations count source footage once; candidate windows overlap and are not independent.",
                  "Presence eligibility must be recomputed after concatenation; source boundaries have different history.",
                  "Byte hashes detect identical files, not visually duplicated performances with different encodings.",
                  "This freezes benchmark inputs; existing trainers do not yet consume this manifest.",
              ]}
    return Audit(manifest if not errors else None, recordings, segments, report)


def text_report(result: Audit) -> str:
    r = result.report
    lines = ["Synthetic ASL benchmark: source audit", "",
             f"Integrity checks passed: {r['integrity_passed']}",
             f"5-/10-sign cross-person tasks with distractors feasible: {r['benchmark_feasible']}",
             f"Ready for stream-generator implementation: {r['ready']}", "",
             "All indexed recordings were read. No source data was modified.",
             "ASL stream instances are retained even when training-query eligibility fails.", ""]
    for split in SPLITS:
        a, n = r["datasets"]["asl"][split], r["datasets"]["ipn"][split]
        coverage = a["coverage"]
        sign_stats = coverage["per_sign"].values()
        lines += [f"{split.upper()}",
                  f"  ASL: {a['subjects']} signers; {a['indexed_recordings']} indexed / "
                  f"{a['valid_recordings']} valid / {a['assigned_recordings']} assigned clips; "
                  f"{a['outside_pool_recordings']} outside this split's sign pool.",
                  f"  Assigned ASL duration: {a['assigned_frames'] / FPS / 60:.2f} min; "
                  f"sign segments: {a['gesture_frames'] / FPS / 60:.2f} min.",
                  f"  {len(coverage['per_sign'])} configured signs; "
                  f"{sum(d['eligible_demonstrations'] for d in sign_stats)} eligible demonstrations; "
                  f"{sum(d['training_query_eligible_instances'] for d in sign_stats)} training-query-eligible instances.",
                  f"  Signs missing source clips: {coverage['signs_missing_source_instances']}",
                  f"  Signs without a usable cross-person demonstration: {coverage['signs_without_cross_person_support']}",
                  "  Same-person ordered pairs from distinct recordings: "
                  f"{sum(d['ordered_same_person_pairs_distinct_recordings'] for d in sign_stats)}"]
        for ways, counts in coverage["vocabulary_feasibility"].items():
            lines.append(f"  {ways}-sign tasks plus distractors: "
                         f"{counts['signer_pairs_with_target_vocabulary_and_distractors']} ordered signer pairs.")
        lines += [f"  IPN: {n['subjects']} subjects; {n['assigned_recordings']} NOG source videos; "
                  f"{n['nog_segments']} NOG segments; {n['nog_frames'] / FPS / 60:.2f} NOG min; "
                  f"{n['nog_hand_frames'] / max(1, n['nog_frames']):.1%} hand presence."]
        for seconds, counts in n["nog_window_ends"].items():
            lines.append(f"  {seconds}s NOG windows: {counts['training_rule_eligible_ends']} training-rule / "
                         f"{counts['self_contained_eligible_ends']} self-contained eligible end positions.")
        lines.append("")
    lines.append("Existing checkpoint background exposure")
    for item in r["existing_checkpoint_exposure"]:
        lines.append(f"  {item['run']}: {len(item['background_validation_subject_overlap'])} validation subjects "
                     f"overlap; {item['use']}.")
    lines += ["", "Limitations", *[f"  {v}" for v in r["limitations"]], "", "Errors", json_text(r["errors"]).rstrip()]
    lines += ["", "Output guide",
              "  splits.json: frozen subjects, ASL sign pools, assigned recordings and allowed NOG ranges.",
              "  recordings.csv: every indexed source file, its hash, assignment/exclusion and validation status.",
              "  segments.csv: assigned sign/NOG segments, exact source frame ranges and presence diagnostics.",
              "  audit.json: detailed coverage, signer-pair vocabularies, counts, errors and rule fingerprints.",
              "  Paths in recordings.csv are relative to that dataset's directory; source='raw'; FPS=30.",
              "  Segment ranges are [start,end); eligibility columns do not exclude evaluation instances.",
              "  Re-run the command with the same --out to check identical output; changed audits are refused.",
              # Retain the original command in the frozen audit's byte-identical report.
              # This historical path remains a compatibility link to benchmarks/asl_detection/source_splits.
              "  Example: .venv/bin/python -m gesture.data.audit --out protocols/asl_synthetic_v1"]
    return "\n".join(lines) + "\n"


def csv_text(rows, fields) -> str:
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def write_audit(result: Audit, out: Path) -> None:
    artifacts = {"audit.json": json_text(result.report), "report.txt": text_report(result),
                 "recordings.csv": csv_text(result.recordings, RECORDING_FIELDS),
                 "segments.csv": csv_text(result.segments, SEGMENT_FIELDS)}
    if result.manifest is not None:
        artifacts["splits.json"] = json_text(result.manifest)
    # Check the entire set before writing anything; never leave an old valid manifest alongside
    # a newly failed audit, or replace a frozen manifest when the local data has changed.
    if out.exists() and any(out.iterdir()):
        names = {p.name for p in out.iterdir()}
        if names != set(artifacts) or any((out / name).read_bytes() != value.encode()
                                          for name, value in artifacts.items()):
            raise ValueError(f"{out}: frozen audit differs; use a new output directory to inspect changes")
        return
    out.mkdir(parents=True, exist_ok=True)
    for name, value in artifacts.items():
        (out / name).write_bytes(value.encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=None, help="root containing asl/ and ipn/")
    parser.add_argument("--runs-dir", type=Path, default=REPO_ROOT / "runs")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ipn-validation-subjects", type=int, default=7)
    args = parser.parse_args()
    dirs = {"asl": ASL_DIR, "ipn": IPN_DIR} if args.data_dir is None else {
        name: args.data_dir / name for name in ("asl", "ipn")}
    try:
        result = audit(dirs, args.seed, args.ipn_validation_subjects, args.runs_dir,
                       progress=lambda message: print(message, flush=True))
        write_audit(result, args.out)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"audit failed: {exc}\n")
    print(text_report(result), end="")
    print(f"Artifacts: {args.out}")
    if not result.report["ready"]:
        parser.exit(1, "Audit found integrity or feasibility problems; see audit.json.\n")


if __name__ == "__main__":
    main()
