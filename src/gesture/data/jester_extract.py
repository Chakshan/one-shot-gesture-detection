"""Extract MediaPipe hand landmarks from the Jester archive, streaming (no JPEGs written to disk).

Standalone: runs in a separate environment with ``mediapipe`` (1.2.3, the same HandLandmarker as the
ASL extraction) and ``opencv-python-headless``, not in the project's own; it imports nothing from
``gesture``. `gesture.data.jester` converts its output into Recordings.

Input: the Jester archive parts (``20bnjester-v1-00``, ``-01``, ``-02``: one gzipped tar split in
pieces, so they are concatenated in order), holding ``20bn-jester-v1/<clip id>/<frame>.jpg`` at 12 fps,
100 px high; and the official labels folder (``train.csv``, ``validation.csv``: ``id;label``).

Output under ``out``: ``<split>/<id>.npz`` with ``hands`` float32 ``[T, 2, 21, 3]`` (normalized x, y,
z; NaN for an empty slot), ``handedness`` str ``[T, 2]``, ``timestamps_ms`` ``[T]``, ``image_width``,
``image_height``; and ``index.csv`` (``video, split, label, num_frames, frames_with_hand,
image_width, image_height, fps``) - the layout of the ASL extraction.

Detector: VIDEO running mode (tracking across frames), up to 2 hands, default confidences (0.5).
Pilot on 150 clips: hand found in 47.9% of all frames but 93.5% of the frames between a clip's first
and last detection (ASL: 94.4%); 71% of clips have a span of at least 0.5 s with 70% presence.
IMAGE mode found fewer (82.8% inside the span), a 0.3 confidence did not add usable clips, and
upscaling the 100 px frames 2-4x found no more hands.

Run: ``python jester_extract.py <labels_dir> <model.task> <out> <part> [<part> ...] [--labels L1,L2]
[--workers N] [--max-per-label N]``.
"""

import argparse
import csv
import os
import subprocess
import tarfile
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

FPS = 12
_MODEL = None


def _init(model):
    global _MODEL
    _MODEL = model


def extract_clip(job):
    """Landmarks of one clip: ``job`` is (id, split, label, out, [(frame name, jpeg bytes)])."""
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    clip, split, label, out, frames = job
    frames = sorted(frames)
    options = vision.HandLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=_MODEL),
                                           running_mode=vision.RunningMode.VIDEO, num_hands=2)
    hands = np.full((len(frames), 2, 21, 3), np.nan, np.float32)
    handedness = np.full((len(frames), 2), "", dtype="<U5")
    width = height = 0
    with vision.HandLandmarker.create_from_options(options) as landmarker:
        for k, (_, data) in enumerate(frames):
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            height, width = img.shape[:2]
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img[:, :, ::-1]))
            result = landmarker.detect_for_video(image, int(round(k * 1000 / FPS)))
            for h, (points, side) in enumerate(zip(result.hand_landmarks[:2], result.handedness[:2])):
                hands[k, h] = [(p.x, p.y, p.z) for p in points]
                handedness[k, h] = side[0].category_name
    path = Path(out) / split / f"{clip}.npz"
    np.savez_compressed(path, hands=hands, handedness=handedness,
                        timestamps_ms=np.round(np.arange(len(frames)) * 1000 / FPS).astype(np.int64),
                        image_width=width, image_height=height)
    found = int((~np.isnan(hands[:, 0, 0, 0])).sum())
    return {"video": clip, "split": split, "label": label, "num_frames": len(frames), "frames_with_hand": found,
            "image_width": width, "image_height": height, "fps": FPS}


def wanted_clips(labels_dir: Path, labels: set[str] | None, max_per_label: int | None) -> dict[str, tuple[str, str]]:
    """Clip id -> (split, label) for the official train and validation splits."""
    out, counts = {}, {}
    for split, name in (("train", "train.csv"), ("val", "validation.csv")):
        with open(labels_dir / name) as f:
            for row in csv.reader(f, delimiter=";"):
                clip, label = row[0], row[1]
                if labels and label not in labels:
                    continue
                key = (split, label)
                if max_per_label and counts.get(key, 0) >= max_per_label:
                    continue
                counts[key] = counts.get(key, 0) + 1
                out[clip] = (split, label)
    return out


def stream_clips(parts, wanted):
    """Yield (clip id, [(frame name, bytes)]) for wanted clips, reading the concatenated parts once."""
    cat = subprocess.Popen(["cat", *parts], stdout=subprocess.PIPE)
    gunzip = subprocess.Popen(["gzip", "-dc"], stdin=cat.stdout, stdout=subprocess.PIPE, bufsize=1 << 20)
    current, frames, done = None, [], set()
    tar = tarfile.open(fileobj=gunzip.stdout, mode="r|")
    try:
        for member in tar:
            if not member.isfile():
                continue
            clip = member.name.split("/")[-2]
            if clip != current:
                if current in wanted and frames:
                    if current in done:
                        print(f"warning: clip {current} not contiguous in the archive; kept its first run")
                    else:
                        done.add(current)
                        yield current, frames
                current, frames = clip, []
            if clip in wanted:
                frames.append((member.name.split("/")[-1], tar.extractfile(member).read()))
        if current in wanted and frames and current not in done:
            yield current, frames
    except tarfile.ReadError as e:  # truncated archive (e.g. a missing last part): drop the clip in progress
        print(f"warning: archive ended early ({e}); stopped there", flush=True)
    gunzip.wait()
    cat.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("labels_dir", type=Path)
    parser.add_argument("model")
    parser.add_argument("out", type=Path)
    parser.add_argument("parts", nargs="+")
    parser.add_argument("--labels", help="comma-separated labels to keep (default: all)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--max-per-label", type=int, help="per split and label")
    args = parser.parse_args()
    labels = set(args.labels.split(",")) if args.labels else None
    wanted = wanted_clips(args.labels_dir, labels, args.max_per_label)
    for split in ("train", "val"):
        (args.out / split).mkdir(parents=True, exist_ok=True)
    print(f"{len(wanted)} clips wanted", flush=True)
    rows = []
    jobs = ((clip, *wanted[clip], str(args.out), frames) for clip, frames in stream_clips(args.parts, wanted))
    with Pool(args.workers, initializer=_init, initargs=(args.model,)) as pool:
        for row in pool.imap_unordered(extract_clip, jobs, chunksize=4):
            rows.append(row)
            if len(rows) % 2000 == 0:
                print(f"{len(rows)} clips", flush=True)
    rows.sort(key=lambda r: (r["split"], int(r["video"])))
    with open(args.out / "index.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"done: {len(rows)} of {len(wanted)} wanted clips", flush=True)


if __name__ == "__main__":
    main()
