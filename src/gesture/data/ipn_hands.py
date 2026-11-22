"""Download IPN HandS and convert it into Recordings.

IPN HandS (Benitez-Garcia et al., Applied Sciences 2025, CC BY 4.0) adds per-frame hand landmarks
and refined temporal annotations to the 200 IPN Hand videos. Documentation:
https://github.com/GibranBenitez/IPN-hand/blob/master/README_HandS.md

We use three of its archives: the temporal annotations, the manually corrected landmarks
(``corrected`` source) and the raw MediaPipe Hands predictions (``raw`` source). The MediaPipe
Holistic archive is not needed. All files share one timeline: frames extracted from the original
videos at 30 fps, numbered from 1. That timeline differs from the original IPN Hand release's
``Annot_List.txt``, which must not be mixed in.
"""

import csv
import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from gesture.config import DATA_DIR, IMAGE_HEIGHT, IMAGE_WIDTH, LANDMARK_DIMS, NUM_LANDMARKS
from gesture.data.features import hand_size
from gesture.data.recording import Recording, Source, VideoInfo, recording_path, video_index_path

NUM_CLASSES = 15  # 14 gestures + non-gesture (classes.txt)


@dataclass(frozen=True)
class Archive:
    """One downloadable IPN HandS zip.

    Attributes:
        filename: Name of the zip on Google Drive and on disk.
        drive_id: Google Drive file id from the official README.
        sha256: Expected checksum of the zip.
        extract_to: Subdirectory of ``data/extracted`` to unpack into.
    """

    filename: str
    drive_id: str
    sha256: str
    extract_to: str


ANNOTATIONS = Archive(
    "IPN_HandS_annotations.zip",
    "1HybcqZqnNKZGgJJXCMjj6tLFbpsNP_a1",
    # The README lists 4686a2eb...ec71 for this file, but the copy served by the official Drive
    # link (downloaded 2026-11-21) hashes to the value below. Its contents match the README's
    # description (200 annotation files, classes, 148/52 splits, frame counts); its README.txt is
    # timestamped ~10 h after the other members, so the zip was most likely repacked after the
    # checksums were published. The two landmark archives match the README's checksums exactly.
    "520dfbf3d52ecab6535d8841bba55e94d6b512596ed1cff4505d2c1345bcbaec",
    "annotations",
)
ARCHIVES = (
    ANNOTATIONS,
    Archive(
        "IPN_HandS_landmarks_GT.zip",
        "1pbCWxfzGZyexHe89lZtGgnHWfa958XJv",
        "493bf53638d5b1477e28f05c41884f0cabdcb7b84f20d68f3d5d94e0b46fad4d",
        "",  # the zip already contains a top-level landmarks_gt/ folder
    ),
    Archive(
        "IPN_HandS_landmarks_MPHands.zip",
        "1Y-3_MUHJ6OYpv-BNof5vYDRR4YNgrGQ2",
        "e511bb2b902207b82a296190daadc30a057f3abc16f628579542d2b1274ce598",
        "",  # the zip already contains a top-level landmarks_mp_hands/ folder
    ),
)

LANDMARK_DIR_BY_SOURCE: dict[Source, str] = {
    "raw": "landmarks_mp_hands",
    "corrected": "landmarks_gt",
}


# ---------------------------------------------------------------------------------------------
# Download and extraction
# ---------------------------------------------------------------------------------------------


def download(archive: Archive, data_dir: Path = DATA_DIR) -> None:
    """Download an archive unless a copy with the right checksum is already on disk."""
    path = data_dir / "downloads" / archive.filename
    if path.exists():
        actual = _sha256(path)
        if actual != archive.sha256:
            raise RuntimeError(
                f"{path} exists but its SHA-256 is {actual}, expected {archive.sha256}. "
                "Delete it to download again."
            )
        print(f"  {archive.filename}: already downloaded")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://drive.usercontent.google.com/download?id={archive.drive_id}&export=download&confirm=t"
    print(f"  {archive.filename}: downloading")
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".part")
    tmp = Path(tmp_name)
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "gesture-data-prep"})
        with urllib.request.urlopen(request) as response, open(fd, "wb") as out:
            shutil.copyfileobj(response, out, length=1 << 20)
        actual = _sha256(tmp)
        if actual != archive.sha256:
            raise RuntimeError(
                f"Downloaded {archive.filename} has SHA-256 {actual}, expected {archive.sha256}. "
                "Google Drive may have served an error page or a changed file."
            )
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def extract(archive: Archive, data_dir: Path = DATA_DIR) -> None:
    """Unpack an archive once; a marker file records that extraction finished."""
    extracted = data_dir / "extracted"
    marker = extracted / f".done-{archive.filename}"
    if marker.exists():
        print(f"  {archive.filename}: already extracted")
        return
    print(f"  {archive.filename}: extracting")
    target = extracted / archive.extract_to
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(data_dir / "downloads" / archive.filename) as zf:
        zf.extractall(target)  # zipfile drops absolute paths and ".." components
    marker.touch()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------------------------


def convert(data_dir: Path = DATA_DIR) -> None:
    """Write the video index and every (video, source) Recording not already on disk.

    To rebuild after changing the conversion, delete ``data/processed``.
    """
    extracted = data_dir / "extracted"
    videos = read_video_index(extracted / ANNOTATIONS.extract_to)
    save_video_index(videos, data_dir)
    built = skipped = 0
    for info in videos:
        segments = parse_segments(
            (extracted / ANNOTATIONS.extract_to / "temporal_annotations" / f"{info.video}.txt").read_text()
        )
        for source, subdir in LANDMARK_DIR_BY_SOURCE.items():
            if recording_path(info.video, source, data_dir).exists():
                skipped += 1
                continue
            frames = json.loads((extracted / subdir / f"{info.video}.json").read_text())
            save_recording(build_recording(info.video, info.num_frames, frames, segments), source, data_dir)
            built += 1
            if built % 50 == 0:
                print(f"  built {built} recordings")
    print(f"  built {built}, already present {skipped}")


def read_video_index(annotations_dir: Path) -> list[VideoInfo]:
    """Video list with subject, official split and frame count, cross-checked against the split lists."""
    with (annotations_dir / "frame_counts.csv").open(newline="") as f:
        videos = [
            VideoInfo(row["video"], subject_of(row["video"]), row["set"], int(row["frames_ipnhands"]))
            for row in csv.DictReader(f)
        ]
    for split in ("train", "test"):
        listed = set((annotations_dir / "splits" / f"{split}_list.txt").read_text().split())
        if listed != {v.video for v in videos if v.split == split}:
            raise ValueError(f"splits/{split}_list.txt disagrees with frame_counts.csv")
    return sorted(videos, key=lambda v: v.video)


def subject_of(video: str) -> str:
    """Subject id from an IPN Hand video name: ``"1CM1_1_R_#217"`` -> ``"1CM1_1"``.

    Checked on the full dataset: this yields 50 subjects with exactly 4 videos each.
    """
    return "_".join(video.split("_")[:2])


def parse_segments(text: str) -> np.ndarray:
    """Convert annotation lines ``class_id, start, end`` (1-based, end included) to 0-based, end excluded.

    A segment annotated as frames 41-72 becomes ``(class_id, 40, 72)``, so ``landmarks[40:72]``
    selects exactly its 32 frames.
    """
    rows = []
    for line in text.splitlines():
        if line.strip():
            class_id, start, end = (int(v) for v in line.split(","))
            if not 0 <= class_id < NUM_CLASSES:
                raise ValueError(f"class id {class_id} outside 0..{NUM_CLASSES - 1}")
            rows.append((class_id, start - 1, end))
    return np.array(rows, dtype=np.int32).reshape(-1, 3)


def pick_hand(hands: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Choose the hand to store for one frame: the only hand, or the larger of two; ignore handedness labels.

    Users may gesture with either hand, so there is no "expected" side to match MediaPipe's
    Left/Right labels against. The rule only uses information available live.

    Evidence (all 200 videos, raw MediaPipe Hands scored against the corrected landmarks; a pick
    counts as correct when its mean keypoint distance to the corrected gesturing hand is below
    0.05 in normalized image units). During gesture frames this rule picks the right hand in about
    85.5% of frames, a wrong or badly localized hand in 3.8%, and nothing in 10.7%. The misses are
    MediaPipe not detecting any hand; no picking rule can recover them. Breaking two-hand ties by
    matching labels against a known gesturing side scored the same during gestures, and keeping
    only hands labeled with that side scored 85.0% / 2.5% / 12.5%. Two hands appear in only about
    0.6% of raw gesture frames, so the two-hand rule barely affects results on IPN Hand.

    Known cost: when the gesturing hand is lowered out of view, a lone visible hand is the other
    hand. This rule then stores that hand in about 5.9% of non-gesture frames, versus 1.3% for a
    rule that rejects hands with the wrong label. That hand's movement becomes background input.
    A more principled upgrade, if needed, is to score every visible hand and keep the best match.

    "Larger" uses `gesture.data.features.hand_size` (palm segments, in pixels), the same measure
    the features use. The measurement above compared a single wrist-to-middle-knuckle length in
    normalized coordinates instead; the choice only matters in frames with two hands.
    """
    if not hands:
        return None
    image_size = np.array([IMAGE_WIDTH, IMAGE_HEIGHT])

    def size(hand: dict[str, Any]) -> float:
        xy = np.array([hand["landmarks"][str(i)][:2] for i in range(NUM_LANDMARKS)]) * image_size
        return float(hand_size(xy))

    return max(hands, key=size)


def build_recording(video: str, num_frames: int, frames: dict[str, Any], segments: np.ndarray) -> Recording:
    """Build a Recording from one IPN HandS landmark JSON (already parsed) and its segments."""
    landmarks = np.full((num_frames, NUM_LANDMARKS, LANDMARK_DIMS), np.nan, dtype=np.float32)
    present = np.zeros(num_frames, dtype=bool)
    seen = np.zeros(num_frames, dtype=bool)
    for key, frame in frames.items():
        index = _frame_index(video, key)
        if not 0 <= index < num_frames:
            raise ValueError(f"{video}: frame key {key!r} outside the {num_frames} frames in frame_counts.csv")
        seen[index] = True
        hand = pick_hand(frame.get("hand_landmarks") or [])
        if hand is not None:
            landmarks[index] = [hand["landmarks"][str(i)] for i in range(NUM_LANDMARKS)]
            present[index] = True
    if not seen.all():
        raise ValueError(f"{video}: {int((~seen).sum())} frames missing from the landmark file")
    return Recording(video, subject_of(video), landmarks, present, segments)


def _frame_index(video: str, key: str) -> int:
    """``"<video>_000001.jpg"`` -> 0."""
    prefix, suffix = f"{video}_", ".jpg"
    if not (key.startswith(prefix) and key.endswith(suffix)):
        raise ValueError(f"Unexpected frame key {key!r} in {video}")
    return int(key[len(prefix) : -len(suffix)]) - 1


# ---------------------------------------------------------------------------------------------
# Writing (read side: gesture.data.recording)
# ---------------------------------------------------------------------------------------------


def save_recording(rec: Recording, source: Source, data_dir: Path = DATA_DIR) -> None:
    """Write a Recording atomically, so an interrupted run never leaves a half-written file."""
    path = recording_path(rec.video, source, data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".npz.tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez_compressed(
                f, subject=np.array(rec.subject), landmarks=rec.landmarks, present=rec.present, segments=rec.segments
            )
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def save_video_index(videos: list[VideoInfo], data_dir: Path = DATA_DIR) -> None:
    path = video_index_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["video", "subject", "split", "num_frames"])
        writer.writerows((v.video, v.subject, v.split, v.num_frames) for v in videos)
