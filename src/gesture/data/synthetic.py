"""Paired synthetic ASL detection examples from a reserved evaluation split (no inference).

    .venv/bin/python -m gesture.data.synthetic --out runs/asl_detection/validation/example

Consumes the frozen source audit, verifies the source hashes, and writes two Recordings,
separate demonstrations, complete source/annotation manifests, an offline animated HTML
preview and report.txt. Refuses existing outputs. Five or ten unique targets occur once each;
unregistered signs replace duration-matched NOG in the mixed condition. One target
pair has a 0.3s annotation-to-annotation gap, made by cutting ONLY A00 clip edges.

Select --ways 10 for a 120-second case with four distractors, and optionally choose both
--demo-subject and --stream-subject. The default remains five signs and 60 seconds.

The standalone command uses validation. The suite generator can explicitly select test sources.
Examples use only their chosen split,
no interpolation, no invented missing frames, no tracking-quality filter on stream signs,
and no source-frame reuse within either stream. Source files remain unchanged. The two
conditions intentionally share footage. Inputs must have the same image size: a Recording
has one coordinate system, so silently mixing aspect ratios would distort model features.
"""

import argparse
import csv
import hashlib
import json
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from gesture.config import ASL_DIR, ASL_SOURCE_SPLITS, FPS, IPN_DIR
from gesture.data.audit import digest, json_text
from gesture.data.recording import (Recording, VideoInfo, load_recording, recording_path,
                                    save_recording, save_video_index, video_index_path)
from gesture.data.synthetic_metadata import CASE_MANIFEST, STREAM_ANNOTATIONS
from gesture.data.synthetic_selection import SelectionHistory


@dataclass(frozen=True)
class ExampleSettings:
    seed: int = 0
    seconds: float = 60.0
    adjacent_gap_s: float = 0.3
    replacement_margin_s: float = 3.0
    min_nog_presence: float = 0.5
    ways: int = 5
    distractor_events: int = 2
    demo_subject: str | None = None
    stream_subject: str | None = None

    def __post_init__(self):
        if self.ways not in (5, 10):
            raise ValueError("ways must be 5 or 10")
        if not isinstance(self.distractor_events, int) or not 1 <= self.distractor_events < self.ways:
            raise ValueError("distractor_events must be positive and smaller than ways")
        if bool(self.demo_subject) != bool(self.stream_subject):
            raise ValueError("provide both demo_subject and stream_subject")
        if self.demo_subject and self.demo_subject == self.stream_subject:
            raise ValueError("demonstration and stream people must differ")
        if not np.isfinite(self.seconds) or self.seconds <= 0:
            raise ValueError("seconds must be finite and positive")
        if not 0.2 <= self.adjacent_gap_s <= 0.5:
            raise ValueError("adjacent_gap_s must lie in [0.2, 0.5]")
        if not np.isfinite(self.replacement_margin_s) or self.replacement_margin_s < 3:
            raise ValueError("replacement_margin_s must be at least 3 (the current encoder's window cap)")
        if not .5 <= self.min_nog_presence <= 1:
            raise ValueError("min_nog_presence must lie in [0.5, 1]")


class Sources:
    """Frozen membership and hashes, with a cache of verified raw Recordings."""

    def __init__(self, protocol: Path, data_dirs: dict[str, Path], split="val"):
        if split not in ("val", "test"):
            raise ValueError("evaluation sources require val or test split")
        self.split = split
        self.split_label = "validation" if split == "val" else "test"
        self.protocol, self.data_dirs, self.cache = protocol, data_dirs, {}
        self.manifest = json.loads((protocol / "splits.json").read_text())
        m = self.manifest
        if m["schema_version"] != 1 or m["source"] != "raw" or m["fps"] != FPS:
            raise ValueError("unsupported frozen protocol version, source or frame rate")
        with (protocol / "recordings.csv").open() as f:
            records = list(csv.DictReader(f))
        self.rows = {(r["dataset"], r["video"]): r for r in records}
        if len(self.rows) != len(records):
            raise ValueError("duplicate source inventory entries")
        for dataset in ("asl", "ipn"):
            if digest(video_index_path(data_dirs[dataset])) != m[dataset]["index_sha256"]:
                raise ValueError(f"{dataset}: source index differs from frozen audit")
            h = hashlib.sha256()
            for row in sorted((r for r in records if r["dataset"] == dataset), key=lambda r: r["video"]):
                h.update(f"{row['video']}\0{row['sha256']}\n".encode())
            if h.hexdigest() != m[dataset]["recordings_sha256"]:
                raise ValueError(f"{dataset}: source inventory differs from frozen manifest")

    def get(self, dataset: str, video: str) -> Recording:
        key = dataset, video
        if key not in self.cache:
            row = self.rows[key]
            if video not in self.manifest[dataset]["recordings"][self.split] or row["protocol_split"] != self.split:
                raise ValueError(f"{dataset}/{video}: source is not assigned to {self.split_label}")
            if digest(recording_path(video, "raw", self.data_dirs[dataset])) != row["sha256"]:
                raise ValueError(f"{dataset}/{video}: source hash differs from frozen audit")
            rec = load_recording(video, "raw", self.data_dirs[dataset])
            if rec.subject != row["subject"] or rec.num_frames != int(row["num_frames"]):
                raise ValueError(f"{dataset}/{video}: source metadata differs from frozen audit")
            if rec.subject not in self.manifest[dataset]["subjects"][self.split]:
                raise ValueError(f"{dataset}/{video}: subject is not assigned to {self.split_label}")
            self.cache[key] = rec
        return self.cache[key]

    def asl_instances(self):
        instances = []
        for video in self.manifest["asl"]["recordings"][self.split]:
            rec = self.get("asl", video)
            signs = [(str(c), int(a), int(b)) for c, (a, b) in zip(rec.labels, rec.bounds) if c != "A00"]
            if len(signs) != 1 or signs[0][0] not in self.manifest["asl"]["gestures"][self.split]:
                raise ValueError(f"{video}: expected one {self.split_label}-pool sign")
            code, start, end = signs[0]
            instances.append({"video": video, "subject": rec.subject, "label": code,
                              "start": start, "end": end,
                              "support_eligible": rec.present[start:end].mean() >= self.manifest["rules"]["min_demo_presence"]})
        return instances


def source_part(sources: Sources, dataset: str, video: str, start: int, end: int, kind: str) -> dict:
    rec = sources.get(dataset, video)
    if not 0 <= start < end <= rec.num_frames:
        raise ValueError("source part has invalid frame range")
    if dataset == "ipn" and not any(a <= start < end <= b for a, b in sources.manifest["ipn"]["nog_segments"][video]):
        raise ValueError("background part reaches outside an authorized NOG segment")
    return {"dataset": dataset, "video": video, "subject": rec.subject,
            "source_start": start, "source_end": end, "kind": kind,
            "source_sha256": sources.rows[dataset, video]["sha256"]}


class NogAllocator:
    """Sample disjoint, hand-visible NOG crops; keeps the unused portions available."""

    def __init__(self, sources: Sources, rng, min_presence: float):
        self.sources, self.rng, self.min_presence = sources, rng, min_presence
        self.free = [(v, a, b) for v, ranges in sorted(sources.manifest["ipn"]["nog_segments"].items())
                     if v in sources.manifest["ipn"]["recordings"][sources.split] for a, b in ranges]

    def take(self, frames: int) -> list[dict]:
        out = []
        while frames:
            desired = min(frames, 6 * FPS)
            selected = None
            # Prefer full-sized pieces; allow smaller pieces if no large eligible crop remains.
            order = self.rng.permutation(len(self.free))
            for allow_short in (False, True):
                for i in order:
                    video, a, b = self.free[i]
                    n = min(desired, b - a)
                    if (not allow_short and n < desired) or n < min(FPS, frames):
                        continue
                    rec = self.sources.get("ipn", video)
                    prefix = np.r_[0, rec.present[a:b].cumsum()]
                    starts = np.flatnonzero((prefix[n:] - prefix[:-n]) >= n * self.min_presence)
                    if len(starts):
                        start = a + int(starts[self.rng.integers(len(starts))])
                        selected = int(i), video, a, b, start, start + n
                        break
                if selected is not None:
                    break
            if selected is None:
                raise ValueError(f"insufficient disjoint {self.sources.split_label} NOG with {self.min_presence:.0%} hand presence")
            i, video, a, b, start, end = selected
            self.free.pop(i)
            self.free.extend((video, x, y) for x, y in ((a, start), (end, b)) if x < y)
            out.append(source_part(self.sources, "ipn", video, start, end, "nog"))
            frames -= end - start
        return out


def assemble(sources: Sources, parts: list[dict], video: str, asl_subject: str):
    coords, masks, labels, bounds, timeline = [], [], [], [], []
    sizes, offset = set(), 0
    for i, part in enumerate(parts):
        rec = sources.get(part["dataset"], part["video"])
        sizes.add(rec.image_size)
        a, b = part["source_start"], part["source_end"]
        part.update(part=i, start=offset, end=offset + b - a)
        coords.append(rec.landmarks[a:b])
        masks.append(rec.present[a:b])
        for label, (x, y) in zip(rec.labels, rec.bounds):
            x, y = max(a, int(x)), min(b, int(y))
            if y <= x:
                continue
            labels.append(str(label))
            bounds.append((offset + x - a, offset + y - a))
            activity = "idle" if label == "A00" else part["kind"]
            timeline.append({"condition": video, "part": i, "activity": activity, "label": str(label),
                             "start": offset + x - a, "end": offset + y - a,
                             "dataset": part["dataset"], "source_video": rec.video,
                             "source_start": x, "source_end": y, "source_subject": rec.subject})
        offset += b - a
    if len(sizes) != 1:
        raise ValueError("source image sizes differ; a shared coordinate transform must be defined first")
    rec = Recording(video, f"SYNTH_{asl_subject}", np.concatenate(coords), np.concatenate(masks),
                    np.asarray(bounds, np.int32), np.asarray(labels), sizes.pop())
    return rec, timeline


def build(sources: Sources, settings: ExampleSettings, selection: SelectionHistory | None = None):
    rng = np.random.default_rng(settings.seed)
    instances = sources.asl_instances()
    by_person, supports = {}, {}
    for row in instances:
        by_person.setdefault(row["subject"], {}).setdefault(row["label"], []).append(row)
        if row["support_eligible"]:
            supports.setdefault(row["subject"], {}).setdefault(row["label"], []).append(row)
    pairs = [(a, b, sorted(set(supports[a]) & set(by_person[b])))
             for a in sorted(supports) for b in sorted(by_person)
             if a != b and len(by_person[b]) >= settings.ways + settings.distractor_events
             and len(set(supports[a]) & set(by_person[b])) >= settings.ways]
    if settings.demo_subject:
        pairs = [p for p in pairs if p[:2] == (settings.demo_subject, settings.stream_subject)]
    if not pairs:
        raise ValueError(f"no requested {sources.split_label} signer pair supports the target and distractor vocabularies")
    demo_person, stream_person, common = sorted(pairs, key=lambda p: (-len(p[2]), p[0], p[1]))[0]
    vocabulary = sorted(rng.choice(common, settings.ways, replace=False).tolist() if selection is None
                        else selection.labels(common, settings.ways, stream_person, "target", rng))
    order = rng.permutation(vocabulary).tolist()
    def choose_recording(rows):
        return rows[rng.integers(len(rows))] if selection is None else selection.recording(rows, rng)
    target_rows = [choose_recording(by_person[stream_person][c]) for c in order]
    demo_rows = [choose_recording(supports[demo_person][c]) for c in vocabulary]
    unknown_codes = sorted(set(by_person[stream_person]) - set(vocabulary))
    unknown_codes = (rng.choice(unknown_codes, settings.distractor_events, replace=False).tolist()
                     if selection is None else selection.labels(unknown_codes, settings.distractor_events,
                                                                 stream_person, "distractor", rng))
    unknown_rows = [choose_recording(by_person[stream_person][c]) for c in unknown_codes]
    targets = [source_part(sources, "asl", r["video"], 0, sources.get("asl", r["video"]).num_frames, "target")
               for r in target_rows]
    # Keep exactly nine frames by default between the second and third annotated targets.
    # Crop idle edges only; no gesture frame, interpolation or fabricated padding is involved.
    left, right = target_rows[1:3]
    tail = targets[1]["source_end"] - left["end"]
    head = right["start"]
    gap = round(settings.adjacent_gap_s * FPS)
    if tail + head < gap:
        # Reorder the selected performances, without dropping a sign or filtering its tracking.
        candidates = [(i,j) for i in range(len(targets)) for j in range(len(targets)) if i != j
                      and targets[i]["source_end"] - target_rows[i]["end"] + target_rows[j]["start"] >= gap]
        if not candidates:
            raise ValueError("selected clips have too little natural idle footage for the adjacent gap")
        i,j = candidates[0]
        remaining = [k for k in range(len(targets)) if k not in (i,j)]
        indices = remaining[:1] + [i,j] + remaining[1:]
        targets = [targets[k] for k in indices]
        target_rows = [target_rows[k] for k in indices]
        left,right = target_rows[1:3]
        tail = targets[1]["source_end"] - left["end"]
        head = right["start"]
    tail_keep = min(tail, gap // 2)
    head_keep = min(head, gap - tail_keep)
    tail_keep += gap - tail_keep - head_keep
    targets[1]["source_end"] = left["end"] + tail_keep
    targets[2]["source_start"] = right["start"] - head_keep
    total = round(settings.seconds * FPS)
    background = total - sum(p["source_end"] - p["source_start"] for p in targets)
    margin = round(settings.replacement_margin_s * FPS)
    unknown_parts = [source_part(sources, "asl", r["video"], 0, sources.get("asl", r["video"]).num_frames,
                                 "distractor") for r in unknown_rows]
    # Gap 2 is the adjacent pair (its retained idle frames are inside the clips).
    eligible_gaps = [i for i in range(1, settings.ways) if i != 2]
    last_gap = len(eligible_gaps)-2 if len(eligible_gaps)>settings.distractor_events else len(eligible_gaps)-1
    replacement_gaps = [eligible_gaps[i] for i in np.linspace(0,last_gap,settings.distractor_events,dtype=int)]
    gap_sizes = np.full(settings.ways+1,FPS)
    gap_sizes[2] = 0
    for i,part in zip(replacement_gaps,unknown_parts):
        gap_sizes[i] = 2*margin + part["source_end"] - part["source_start"]
    spare = background - int(gap_sizes.sum())
    if spare < 0:
        raise ValueError(f"stream is too short for intact signs and {settings.replacement_margin_s:g}s replacement margins")
    weights = np.ones(settings.ways+1)
    weights[2] = 0
    weights[replacement_gaps] = 23/18
    extra = rng.multinomial(spare, weights/weights.sum())
    gap_sizes += extra
    allocator = NogAllocator(sources, rng, settings.min_nog_presence)
    control, mixed = [], []
    replacement = dict(zip(replacement_gaps,unknown_parts))
    unknown_at_gap = dict(zip(replacement_gaps,unknown_rows))
    replacement_slots = []
    cursor = 0
    for i, n in enumerate(gap_sizes.tolist()):
        if i in replacement:
            part = replacement[i]
            length = part["source_end"] - part["source_start"]
            before = (n - length) // 2
            after = n - before - length
            front = allocator.take(before)
            replacement_nog = allocator.take(length)
            back = allocator.take(after)
            control.extend([dict(p) for p in front + replacement_nog + back])
            mixed.extend([dict(p) for p in front] + [dict(part)] + [dict(p) for p in back])
            replacement_slots.append({"start": cursor + before, "end": cursor + before + length,
                                      "unregistered_sign": unknown_at_gap[i]["label"]})
        else:
            parts = allocator.take(n)
            control.extend(dict(p) for p in parts)
            mixed.extend(dict(p) for p in parts)
        cursor += n
        if i < settings.ways:
            control.append(dict(targets[i]))
            mixed.append(dict(targets[i]))
            cursor += targets[i]["source_end"] - targets[i]["source_start"]
    streams, timelines, parts = {}, {}, {"control": control, "mixed": mixed}
    for condition in parts:
        streams[condition], timelines[condition] = assemble(sources, parts[condition], condition, stream_person)
    source_fingerprints = {str(name): digest(sources.protocol / name)
                           for name in ("splits.json", "recordings.csv")}
    manifest = {"schema_version": 1, "purpose": "validation pipeline example; not a performance estimate",
                "settings": asdict(settings), "fps": FPS, "split": sources.split, "vocabulary": vocabulary,
                "demo_subject": demo_person, "stream_asl_subject": stream_person,
                "stream_subject_note": "Recording.subject is synthetic; NOG contributors are listed per part",
                "protocol_sha256": source_fingerprints, "code_sha256": digest(Path(__file__)),
                "demonstrations": [{k: v for k, v in row.items() if k != "support_eligible"}
                                   | {"source_sha256": sources.rows["asl", row["video"]]["sha256"]}
                                   for row in demo_rows],
                "replacement_slots": replacement_slots, "streams": parts,
                "image_size": streams["control"].image_size,
                "transform": "none; original normalized landmarks and missing-frame masks copied exactly",
                "nog_sampling": f"nonoverlapping source crops with >={settings.min_nog_presence:.0%} hand presence per crop; no interpolation",
                "adjacent_target_indices": [1, 2],
                "limitations": ["one vocabulary, one signer pair and one arrangement",
                                "hard joins between independent recordings can introduce motion jumps",
                                "NOG people/capture conditions differ from the primary ASL performer",
                                "the two conditions intentionally share source footage",
                                "only source A00 edges at the adjacent target pair are shortened",
                                "three-second replacement margins match the initial conv window cap, not the TCN receptive field"]}
    if selection is not None:
        manifest["selection_rule"] = "least-used target/distractor signs, then person-sign use; least-used recordings; seeded ties"
        manifest["selection_code_sha256"] = digest(Path(__file__).with_name("synthetic_selection.py"))
    if sources.split == "test":
        manifest["purpose"] = "held-out test case; apply validation-selected thresholds without fitting"
    if settings.replacement_margin_s != 3:
        manifest["limitations"][-1] = (f"replacement isolation requires model input history no longer than "
                                       f"{settings.replacement_margin_s:g}s; architecture-specific detection still needs verification")
    verify(sources, streams, timelines, manifest)
    return streams, timelines, manifest


def verify(sources, streams, timelines, manifest):
    """Independently reconstruct every part and check pairing, membership and full annotations."""
    vocabulary = set(manifest["vocabulary"])
    if set(streams) != {"control", "mixed"} or set(timelines) != set(streams):
        raise ValueError("both control and mixed streams are required")
    expected_length = round(manifest["settings"]["seconds"] * FPS)
    demo_videos = {r["video"] for r in manifest["demonstrations"]}
    ways = manifest["settings"]["ways"]
    distractor_events = manifest["settings"]["distractor_events"]
    if (ways not in (5,10) or len(vocabulary) != ways or len(manifest["demonstrations"]) != ways
            or {d["label"] for d in manifest["demonstrations"]} != vocabulary
            or manifest["demo_subject"] == manifest["stream_asl_subject"]):
        raise ValueError("example needs its configured vocabulary and different demonstration/stream people")
    for demo in manifest["demonstrations"]:
        rec = sources.get("asl", demo["video"])
        a, b = demo["start"], demo["end"]
        if rec.subject != manifest["demo_subject"] or rec.present[a:b].mean() < sources.manifest["rules"]["min_demo_presence"]:
            raise ValueError("demonstration fails subject or tracking requirements")
        if (demo["label"], a, b) not in [(str(c), int(x), int(y)) for c, (x, y) in zip(rec.labels, rec.bounds)]:
            raise ValueError("demonstration annotation disagrees with source")
    targets = {}
    for condition, rec in streams.items():
        if rec.num_frames != expected_length:
            raise ValueError("stream length differs from requested duration")
        occupied, expected_annotations, cursor = {}, [], 0
        for part in manifest["streams"][condition]:
            original = sources.get(part["dataset"], part["video"])
            a, b = part["source_start"], part["source_end"]
            x, y = part["start"], part["end"]
            if (x != cursor or y - x != b - a or not 0 <= a < b <= original.num_frames
                    or part["subject"] != original.subject
                    or part["source_sha256"] != sources.rows[part["dataset"], part["video"]]["sha256"]):
                raise ValueError("source mapping has invalid offsets, identity or hash")
            cursor = y
            if part["dataset"] == "ipn":
                if part["kind"] != "nog" or not any(left <= a < b <= right for left, right in sources.manifest["ipn"]["nog_segments"][part["video"]]):
                    raise ValueError("background part reaches outside authorized NOG")
                if original.present[a:b].mean() < manifest["settings"]["min_nog_presence"]:
                    raise ValueError("NOG part fails configured hand-presence requirement")
            for label, (left, right) in zip(original.labels, original.bounds):
                left, right = max(a, int(left)), min(b, int(right))
                if left < right:
                    expected_annotations.append((str(label), x + left - a, x + right - a,
                                                 "idle" if label == "A00" else part["kind"]))
            if not np.array_equal(rec.landmarks[x:y], original.landmarks[a:b], equal_nan=True) or not np.array_equal(
                    rec.present[x:y], original.present[a:b]):
                raise ValueError("assembled frames do not match source exactly")
            key = part["dataset"], part["video"]
            if any(max(a, left) < min(b, right) for left, right in occupied.get(key, [])):
                raise ValueError("source frames reused within one condition")
            occupied.setdefault(key, []).append((a, b))
            if part["dataset"] == "asl":
                if original.subject != manifest["stream_asl_subject"] or part["video"] in demo_videos:
                    raise ValueError("stream ASL subject differs or demonstration clip is reused")
                # Every sign frame from this source must be kept, including missing frames.
                for code, (left, right) in zip(original.labels, original.bounds):
                    if code != "A00" and not a <= left < right <= b:
                        raise ValueError("an ASL sign was truncated")
        expected_labels = [(r["label"], r["start"], r["end"]) for r in timelines[condition]]
        if expected_annotations != [(r["label"], r["start"], r["end"], r["activity"]) for r in timelines[condition]]:
            raise ValueError("timeline annotations disagree with source labels")
        if cursor != expected_length:
            raise ValueError("source mapping does not cover full stream")
        if expected_labels != [(str(c), int(a), int(b)) for c, (a, b) in zip(rec.labels, rec.bounds)]:
            raise ValueError("timeline and Recording annotations disagree")
        targets[condition] = [(r["label"], r["start"], r["end"]) for r in timelines[condition]
                              if r["activity"] == "target"]
        if len(targets[condition]) != ways or {c for c, _, _ in targets[condition]} != vocabulary:
            raise ValueError("each registered sign must appear exactly once")
        distractors = [r for r in timelines[condition] if r["activity"] == "distractor"]
        if any(r["label"] in vocabulary for r in distractors) or len(distractors) != (distractor_events if condition == "mixed" else 0):
            raise ValueError("distractor vocabulary/count mismatch")
    if targets["control"] != targets["mixed"]:
        raise ValueError("target annotations differ across conditions")
    if targets["control"][2][1] - targets["control"][1][2] != round(manifest["settings"]["adjacent_gap_s"] * FPS):
        raise ValueError("adjacent target gap mismatch")
    # Check replacement isolation independently of the generator's gap allocation.
    replacements = [p for p in manifest["streams"]["mixed"] if p["kind"] == "distractor"]
    slots = manifest["replacement_slots"]
    if len(slots) != distractor_events or len(replacements) != len(slots):
        raise ValueError("replacement slot count mismatch")
    margin = round(manifest["settings"]["replacement_margin_s"] * FPS)
    previous_end = 0
    for slot, part in zip(slots, replacements):
        a, b = slot["start"], slot["end"]
        rec = sources.get("asl", part["video"])
        code = next(str(code) for code in rec.labels if code != "A00")
        if (not previous_end <= a < b <= expected_length or (a, b) != (part["start"], part["end"])
                or slot["unregistered_sign"] != code):
            raise ValueError("replacement slot differs from its source part")
        for target in manifest["streams"]["mixed"]:
            if target["kind"] == "target" and max(a - target["end"], target["start"] - b) < margin:
                raise ValueError("replacement violates configured target isolation margin")
        previous_end = b
    outside = np.ones(expected_length, bool)
    for slot in manifest["replacement_slots"]:
        outside[slot["start"]:slot["end"]] = False
    if not np.array_equal(streams["control"].landmarks[outside], streams["mixed"].landmarks[outside], equal_nan=True):
        raise ValueError("conditions differ outside replacement slots")
    if not np.array_equal(streams["control"].present[outside], streams["mixed"].present[outside]):
        raise ValueError("presence differs outside replacement slots")


def write_example(sources, settings, out, selection=None):
    if out.exists():
        raise FileExistsError(f"{out} already exists; choose a new output directory")
    streams, timelines, manifest = build(sources, settings, selection)
    from gesture.data.synthetic_preview import write_preview
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".synthetic-", dir=out.parent) as temporary:
        stage = Path(temporary)
        for rec in streams.values():
            save_recording(rec, "raw", stage)
        save_video_index([VideoInfo(r.video, r.subject, sources.split, r.num_frames) for r in streams.values()], stage)
        demo_recs = [sources.get("asl", row["video"]) for row in manifest["demonstrations"]]
        for rec in demo_recs:
            save_recording(rec, "raw", stage / "demos")
        save_video_index([VideoInfo(r.video, r.subject, sources.split, r.num_frames) for r in demo_recs], stage / "demos")
        for condition, rec in streams.items():
            restored = load_recording(rec.video, "raw", stage)
            if not np.array_equal(rec.landmarks, restored.landmarks, equal_nan=True) or not np.array_equal(rec.present, restored.present):
                raise ValueError("written stream failed reload verification")
            manifest.setdefault("output_sha256", {})[condition] = digest(recording_path(rec.video, "raw", stage))
        manifest["preview_code_sha256"] = digest(Path(__file__).with_name("synthetic_preview.py"))
        (stage / CASE_MANIFEST).write_text(json_text(manifest))
        with (stage / STREAM_ANNOTATIONS).open("w", newline="") as f:
            rows = timelines["control"] + timelines["mixed"]
            writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        write_preview(stage / "preview.html", streams, timelines, manifest, demo_recs)
        report = [f"Paired synthetic ASL {sources.split_label} example", "", f"Duration per stream: {settings.seconds}s",
                  f"Demonstration signer: {manifest['demo_subject']}", f"ASL stream signer: {manifest['stream_asl_subject']}",
                  f"Registered signs: {', '.join(manifest['vocabulary'])}",
                  f"Adjacent target gap: {settings.adjacent_gap_s}s (labeled end to next labeled start)",
                  "Source-frame and annotation checks passed; output reload verified.",
                  "", "Target events (same in both streams)"]
        report.extend(f"  {r['label']}: {r['start']/FPS:.3f}s to {r['end']/FPS:.3f}s" for r in timelines["control"] if r["activity"] == "target")
        report += ["", "Replacement slots"] + [f"  {r['unregistered_sign']}: {r['start']/FPS:.3f}s to {r['end']/FPS:.3f}s"
                                                    for r in manifest["replacement_slots"]]
        report += ["", "Hand presence by annotation activity"]
        for condition, rec in streams.items():
            for activity in ("target", "distractor", "nog", "idle"):
                rows = [r for r in timelines[condition] if r["activity"] == activity]
                frames = sum(r["end"]-r["start"] for r in rows)
                present = sum(int(rec.present[r["start"]:r["end"]].sum()) for r in rows)
                share = f"{present/frames:.1%}" if frames else "n/a (no segments)"
                report.append(f"  {condition}/{activity}: {frames/FPS:.2f}s; hand present {share}")
        report += ["", "Files", "  preview.html: offline synchronized animation, demos and seekable timelines",
                   "  case_manifest.json: generation settings, hashes, demonstrations, exact source parts and joins",
                   "  stream_annotations.csv: source-linked annotations; [start,end) frame ranges at 30 fps",
                   "  processed/: two streams in the existing Recording layout",
                   "  demos/: original demonstration recordings in the same layout", "", "Limitations", *manifest["limitations"]]
        (stage / "report.txt").write_text("\n".join(report) + "\n")
        if out.exists():
            raise FileExistsError(out)
        stage.rename(out)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-splits", dest="protocol", metavar="DIR", type=Path, default=ASL_SOURCE_SPLITS,
                        help="frozen source assignments and audit directory")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ways", type=int, choices=(5,10), default=5)
    parser.add_argument("--seconds", type=float, default=None, help="default: 12 seconds per target")
    parser.add_argument("--distractors", type=int, default=None, help="default: two per five targets")
    parser.add_argument("--demo-subject")
    parser.add_argument("--stream-subject")
    args = parser.parse_args()
    dirs = {"asl": ASL_DIR, "ipn": IPN_DIR} if args.data_dir is None else {d: args.data_dir / d for d in ("asl", "ipn")}
    try:
        settings = ExampleSettings(seed=args.seed, seconds=args.seconds if args.seconds is not None else args.ways*12,
                                   ways=args.ways,distractor_events=args.distractors if args.distractors is not None else args.ways*2//5,
                                   demo_subject=args.demo_subject,stream_subject=args.stream_subject)
        manifest = write_example(Sources(args.protocol, dirs), settings, args.out)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"synthetic example failed: {exc}\n")
    print(f"Saved {args.out}/preview.html")
    print(f"Cross-person: {manifest['demo_subject']} -> {manifest['stream_asl_subject']}; signs {manifest['vocabulary']}")


if __name__ == "__main__":
    main()
