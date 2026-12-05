"""Convert our MediaPipe extraction of ASL Citizen's one-handed signs into Recordings.

The extraction (`gesture.data.asl_extract`: MediaPipe Tasks HandLandmarker 1.2.3, a different
MediaPipe from Zenodo's) lives under ``ASL.data_dir / "extracted"``: ``index.csv`` (one row per
clip: ``video``, ``split``, ``gloss``, ``participant``, ``sign_type``, ...) and
``<split>/<video>.npz`` holding ``hands`` float32 ``[T, 2, 21, 3]`` (normalized x, y, z; a slot is
NaN in all values when it has no hand),
``handedness`` str ``[T, 2]`` (MediaPipe's "Left"/"Right", "" for an empty slot),
``timestamps_ms`` ``[T]``, ``image_width`` and ``image_height``. Each kept clip becomes one Recording:

- only glosses ASL Citizen tags ``sign_type == "OneHanded"`` (1,068) that its signers really sign
  with one hand: `select_glosses` drops a gloss when, over its train + val clips (never test), the
  median share of hand frames showing two hands exceeds ``MAX_TWO_HAND_SHARE``. Evidence: per
  gloss that share is near 0 or well above 0.25 (155 glosses over 0.10, 150 over 0.25, 101 over
  0.5), and in 96 of the 101 over 0.5 the other hand's wrist travels over 2 hand sizes (none under
  1), so it signs rather than rests; they are two-handed signs such as SHIRT1, YOUNG, DOCTOR1,
  GUITAR. Kept, the converter's largest-hand rule switches between the two hands mid-sign (a third
  of frame-to-frame flips of the kept hand's Left/Right label come with a wrist jump over 1.5 hand
  sizes). The kept glosses are ``asl_glosses.txt``, written by running this module;
- clips from all three of ASL Citizen's signer splits, kept as ``"train"``, ``"val"`` and ``"test"``,
  except that the test signers in ``TEST_TO_TRAIN`` become training signers (40 / 5 / 6 signers
  with kept clips, instead of 35 / 5 / 11; validation signer P13's only one-handed clip is of a
  dropped gloss). Reason: validation and test signers each recorded nearly the whole
  vocabulary (median 99% of the kept glosses, about 1,000 clips each), training signers a median
  16% (143 clips), so a training gloss had a median of 10 clips, about one per signer, while an
  evaluation pool of 50 glosses uses only a few hundred of a test signer's clips. Moving 5 full-
  vocabulary signers gives every training gloss about 5 more people. They were drawn with
  ``np.random.default_rng(0).choice`` from the 11 test signers; the 6 left include 3 left-handed
  signers (P6, P17, P49: over 90% of clips mirrored), against about 1 in 5 clips mirrored in training;
- resampled to `gesture.config.FPS` by nearest frame on ``timestamps_ms`` (`resample_indices`):
  clips run at 11-30 fps and above, while the rest of the code assumes one frame rate;
- one hand per frame by `gesture.data.features.largest_hand`; frames whose hand has zero size are
  dropped as degenerate;
- mirrored (x -> 1 - x for every landmark) when most of its picked hands are labelled "Left"
  (`mirror_left`). A one-handed sign is made with the signer's dominant hand, so a left-handed
  signer's sign is the mirror image of a right-handed signer's; mirroring makes every clip of a
  class right-handed. Evidence (kept glosses, train + val clips): 18.8% are mirrored (test: 38.4%,
  more left-handed signers); within a clip a median 100% of labelled frames agree with its majority
  (5.6% of clips below 80%; 13% before dropping two-handed glosses); per signer, 27 of 40 have under
  20% of clips mirrored, 8 over 80%, 5 in between, so the label mostly marks the signer's
  handedness. Decided per clip, not per signer, so the mixed signers' clips are each handled on
  their own;
- segments: ``A00`` idle, the sign from the first to the last frame with a hand, ``A00`` idle
  (empty idle segments dropped); clips without any hand are dropped;
- names ``A_<video>`` (spaces as underscores), subjects ``A_<participant>``, codes ``A_<gloss>``.
"""

import csv
import dataclasses
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from gesture.config import FPS
from gesture.data.datasets import ASL
from gesture.data.features import hand_size, largest_hand
from gesture.data.recording import Recording, VideoInfo, recording_path, save_recording, save_video_index

IDLE = "A00"
WRIST_LANDMARK = 0
TEST_TO_TRAIN = frozenset({"P18", "P22", "P35", "P42", "P48"})
MAX_TWO_HAND_SHARE = 0.25
GLOSSES_PATH = Path(__file__).parent / "asl_glosses.txt"


def video_name(video: str) -> str:
    return "A_" + video.replace(" ", "_")


def split_of(row: Mapping[str, str]) -> str:
    """Our split for an index row: ASL Citizen's, with the ``TEST_TO_TRAIN`` signers in training."""
    return "train" if row["split"] == "test" and row["participant"] in TEST_TO_TRAIN else row["split"]


def resample_indices(timestamps_ms: np.ndarray, fps: float = FPS) -> np.ndarray:
    """Source frame nearest to each output frame ``k`` at ``k / fps`` seconds after the first.
    The output spans the source's duration rounded to whole frames (timestamps are rounded to
    milliseconds, so a 30 fps clip ending at 2433 ms keeps all its frames)."""
    t = np.asarray(timestamps_ms, np.float64) - timestamps_ms[0]
    n = int(np.rint(t[-1] * fps / 1000)) + 1
    if len(t) == 1:
        return np.zeros(n, np.int64)
    target = np.arange(n) * 1000 / fps
    j = np.clip(np.searchsorted(t, target), 1, len(t) - 1)
    return np.where(target - t[j - 1] <= t[j] - target, j - 1, j).astype(np.int64)


def _picked(hands: np.ndarray, image_size: tuple[int, int]) -> list[tuple[int, int]]:
    """``(frame, slot)`` of the hand `largest_hand` keeps, for every frame with a hand."""
    slots = ~np.isnan(hands).any(axis=(2, 3))
    picked = []
    for t in np.flatnonzero(slots.any(1)):
        idx = np.flatnonzero(slots[t])
        picked.append((int(t), int(idx[largest_hand(hands[t, idx, :, :2] * np.array(image_size, np.float32))])))
    return picked


def mirror_left(clip: Mapping[str, np.ndarray]) -> tuple[dict, bool]:
    """``clip`` mirrored in the image if more than half of its picked hands are labelled "Left"
    (a tie is not mirrored), else unchanged; also returns whether it was mirrored."""
    image_size = (int(clip["image_width"]), int(clip["image_height"]))
    labels = [clip["handedness"][t, s] for t, s in _picked(clip["hands"], image_size)]
    labels = [label for label in labels if label]
    out = dict(clip)
    flip = bool(labels) and np.mean([label == "Left" for label in labels]) > 0.5
    if flip:
        hands = np.array(clip["hands"])
        hands[..., 0] = 1 - hands[..., 0]
        out["hands"] = hands
    return out, flip


def two_hand_share(clip: Mapping[str, np.ndarray]) -> float:
    """Share of ``clip``'s frames with a hand that show two hands (0 for a clip without hands)."""
    counts = (~np.isnan(clip["hands"]).any(axis=(2, 3))).sum(1)
    return float(np.mean(counts[counts > 0] == 2)) if (counts > 0).any() else 0.0


def select_glosses(extracted: Path) -> list[str]:
    """The one-handed glosses kept (see module docstring), sorted, decided on train + val clips only."""
    with (extracted / "index.csv").open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["sign_type"] == "OneHanded" and r["split"] in ("train", "val")]
    shares: dict[str, list[float]] = {}
    for row in rows:
        with np.load(extracted / row["split"] / f"{row['video']}.npz", allow_pickle=False) as f:
            shares.setdefault(row["gloss"], []).append(two_hand_share({"hands": f["hands"]}))
    return sorted(g for g, v in shares.items() if np.median(v) <= MAX_TWO_HAND_SHARE)


def build_recording(clip: Mapping[str, np.ndarray], video: str, gloss: str,
                    participant: str) -> tuple[Recording | None, int]:
    """One extracted clip as a Recording (None if it has no hand), and how many frames were dropped
    as degenerate (zero hand size)."""
    image_size = (int(clip["image_width"]), int(clip["image_height"]))
    hands = clip["hands"][resample_indices(clip["timestamps_ms"])]  # [T, slots, 21, 3]
    landmarks = np.full(hands.shape[:1] + hands.shape[2:], np.nan, np.float32)
    for t, s in _picked(hands, image_size):
        landmarks[t] = hands[t, s]
    present = ~np.isnan(landmarks).any(axis=(1, 2))
    degenerate = present & ~(hand_size(landmarks[..., :2] * np.array(image_size, np.float32)) > 0)
    present &= ~degenerate
    landmarks[~present] = np.nan
    if not present.any():
        return None, int(degenerate.sum())
    first, last = np.flatnonzero(present)[[0, -1]]
    n = len(present)
    segments = [(IDLE, 0, first), (f"A_{gloss}", first, last + 1), (IDLE, last + 1, n)]
    segments = [s for s in segments if s[2] > s[1]]
    bounds = np.array([(a, b) for _, a, b in segments], np.int32)
    labels = np.array([code for code, _, _ in segments], dtype=str)
    return Recording(video_name(video), f"A_{participant}", landmarks, present, bounds, labels,
                     image_size), int(degenerate.sum())


def trim_sign(rec: Recording, hand_sizes: float) -> Recording:
    """``rec`` with each sign segment cut to the frames whose wrist is within ``hand_sizes`` hand sizes
    (median over the sign, in image height) of its highest point; the cut frames become ``A00`` idle.

    A sign segment runs from the first to the last frame with a hand (`build_recording`), so it also
    holds the hand rising into place and dropping away, and every window ends on the drop. Evidence
    (1,500 train and val clips): the wrist starts at a median y of 0.81 of the image height, peaks at
    0.60 and ends at 0.82, still moving 0.19 hand sizes per frame; the hand touches the image's bottom
    edge in the first frame of 19% of signs and the last of 32%. Trimming at 1.5 hand sizes raised
    validation 20-way accuracy without training from 0.405 to 0.487 (raw features) and 0.618 to 0.649
    (DTW); trained with the position features (`gesture.data.features`), 0.889 -> 0.908 (2 seeds);
    trained without them, no gain (0.864 vs 0.871, 1 seed). A sign that truly travels further than
    ``hand_sizes`` vertically loses part of its motion. A sign is kept whole when it has no hand or
    its trimmed part would be under 3 frames. ASL clips hold one sign; every sign segment is handled.
    """
    segments: list[tuple[str, int, int]] = []
    for label, (a, b) in zip(rec.labels, rec.bounds):
        a, b, label = int(a), int(b), str(label)
        frames = np.flatnonzero(rec.present[a:b]) + a
        if label == IDLE or not len(frames):
            segments.append((label, a, b))
            continue
        y = rec.landmarks[frames, WRIST_LANDMARK, 1]
        size = np.median(hand_size(rec.landmarks[frames, :, :2] * np.array(rec.image_size, np.float32))) / rec.image_size[1]
        active = frames[y <= y.min() + hand_sizes * size]
        start, end = int(active[0]), int(active[-1]) + 1
        if end - start < 3:
            segments.append((label, a, b))
            continue
        segments += [(IDLE, a, start), (label, start, end), (IDLE, end, b)]
    merged: list[tuple[str, int, int]] = []
    for label, a, b in segments:
        if b <= a:
            continue
        if merged and merged[-1][0] == IDLE == label:
            merged[-1] = (IDLE, merged[-1][1], b)
        else:
            merged.append((label, a, b))
    return dataclasses.replace(rec, bounds=np.array([(a, b) for _, a, b in merged], np.int32),
                               labels=np.array([label for label, _, _ in merged], dtype=str))


def convert(data_dir: Path = ASL.data_dir) -> None:
    """Write the video index and every Recording not already on disk (delete ``processed/`` to rebuild)."""
    extracted = data_dir / "extracted"
    with (extracted / "index.csv").open(newline="") as f:
        one_handed = [r for r in csv.DictReader(f) if r["sign_type"] == "OneHanded"]
    rows = [r for r in one_handed if f"A_{r['gloss']}" in ASL.classes]
    videos, no_hand, built, mirrored, degenerate = [], [], 0, 0, 0
    for row in rows:
        path = recording_path(video_name(row["video"]), "raw", data_dir)
        if path.exists():
            with np.load(path) as f:
                num_frames, subject = len(f["present"]), str(f["subject"])
        else:
            with np.load(extracted / row["split"] / f"{row['video']}.npz", allow_pickle=False) as f:
                clip, flip = mirror_left({k: f[k] for k in f.files})
            rec, bad = build_recording(clip, row["video"], row["gloss"], row["participant"])
            degenerate += bad
            if rec is None:
                no_hand.append(row["video"])
                continue
            save_recording(rec, "raw", data_dir)
            num_frames, subject = rec.num_frames, rec.subject
            built, mirrored = built + 1, mirrored + flip
        videos.append(VideoInfo(video_name(row["video"]), subject, split_of(row), num_frames))
    if len({v.video for v in videos}) != len(videos):
        raise ValueError("duplicate video names")
    save_video_index(sorted(videos, key=lambda v: v.video), data_dir)
    print(f"  built {built} (mirrored {mirrored}, degenerate frames dropped {degenerate}), "
          f"already present {len(videos) - built}, dropped without any hand {len(no_hand)}, "
          f"dropped as two-handed {len(one_handed) - len(rows)}")
    print(f"  clips per split: {dict(Counter(v.split for v in videos))}")


if __name__ == "__main__":
    kept = select_glosses(ASL.data_dir / "extracted")
    GLOSSES_PATH.write_text("\n".join(kept) + "\n")
    print(f"wrote {len(kept)} glosses to {GLOSSES_PATH}")
