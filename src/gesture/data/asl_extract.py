"""Extract MediaPipe hand landmarks from ASL Citizen videos, read straight from ASL_Citizen.zip
(no unpacked copy), one compressed .npz per video.

Standalone: runs in a separate environment with ``mediapipe`` (1.2.3) and
``opencv-python-headless``, and imports nothing from ``gesture``. Detector: Tasks HandLandmarker,
VIDEO mode, a fresh landmarker per video, num_hands=2, confidences 0.5, MediaPipe's
``hand_landmarker.task`` model. Output is raw, so no modelling choice (which hand, mirroring,
trimming) is made here. `gesture.data.asl` converts its
output into Recordings.

Jobs come from a CSV (``--jobs``, built by asl_jobs.py) with columns member, split, gloss,
participant, asl_lex_code, sign_type, priority; jobs run in (priority, file) order, so the
one-handed signs finish first.

Output: <out_dir>/<split>/<video stem>.npz, written atomically, containing
    hands         float32 [T, 2, 21, 3]  normalized landmarks (x, y in [0, 1] of width / height,
                                          z relative depth), NaN where that slot has no hand
    handedness    <U5     [T, 2]         MediaPipe "Left"/"Right" as returned (it assumes a mirrored
                                          selfie image; not corrected), "" if none
    score         float32 [T, 2]         handedness confidence, NaN if none
    timestamps_ms float32 [T]            decoder position of each frame (CAP_PROP_POS_MSEC)
    image_width, image_height  int       frame size after OpenCV's automatic rotation
    fps           float                  container frame rate (detector timestamps use it)
    member, split, gloss, participant, asl_lex_code, sign_type, api   str
Slots are in MediaPipe's order per frame, not tracked across frames.
<out_dir>/index.csv is rebuilt at the end of every run. Resumable: existing .npz files are skipped.

Usage: python asl_extract.py --zip ASL_Citizen.zip --jobs jobs.csv --model hand_landmarker.task
--out-dir landmarks [--workers 6] [--limit N]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

MAX_HANDS = 2
FALLBACK_FPS = 30.0
log = logging.getLogger("extract_asl")
_W = {}


def _init_worker(zip_path: str, model_path: str, tmp_dir: str) -> None:
    import cv2
    import mediapipe as mp
    cv2.setNumThreads(1)
    _W.update(zip=zipfile.ZipFile(zip_path), mp=mp, model=model_path, tmp=tmp_dir)


def api_name(model_path: str) -> str:
    import mediapipe as mp
    sha = hashlib.sha256(Path(model_path).read_bytes()).hexdigest()[:12]
    return (f"tasks HandLandmarker VIDEO (mediapipe {mp.__version__}, {Path(model_path).name} "
            f"sha256:{sha}, num_hands=2, det/presence/tracking conf=0.5)")


def process(job: dict, out_path: str) -> dict:
    import cv2
    mp = _W["mp"]
    opts = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=_W["model"]),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_hands=MAX_HANDS,
        min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5, min_tracking_confidence=0.5)
    with tempfile.NamedTemporaryFile(suffix=Path(job["member"]).suffix, dir=_W["tmp"]) as tmp:
        tmp.write(_W["zip"].read(job["member"]))
        tmp.flush()
        cap = cv2.VideoCapture(tmp.name)
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if fps and np.isfinite(fps) and fps > 1 else FALLBACK_FPS
        hands, handed, score, stamps, size = [], [], [], [], None
        with mp.tasks.vision.HandLandmarker.create_from_options(opts) as lm:
            t = 0
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                h, w = bgr.shape[:2]
                if size is None:
                    size = (w, h)
                elif size != (w, h):
                    raise RuntimeError(f"frame size changes within video: {size} -> {(w, h)} at frame {t}")
                img = mp.Image(image_format=mp.ImageFormat.SRGB,
                               data=np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
                res = lm.detect_for_video(img, int(round(t * 1000.0 / fps)))
                fh = np.full((MAX_HANDS, 21, 3), np.nan, np.float32)
                fl = np.full(MAX_HANDS, "", "<U5")
                fs = np.full(MAX_HANDS, np.nan, np.float32)
                for k, (pts, hd) in enumerate(list(zip(res.hand_landmarks, res.handedness))[:MAX_HANDS]):
                    fh[k] = [(p.x, p.y, p.z) for p in pts]
                    fl[k], fs[k] = hd[0].category_name, hd[0].score
                hands.append(fh); handed.append(fl); score.append(fs)
                stamps.append(cap.get(cv2.CAP_PROP_POS_MSEC))
                t += 1
        cap.release()
    if not hands:
        raise RuntimeError("no decodable frames")
    score_a = np.stack(score)
    tmp_out = f"{out_path}.tmp{os.getpid()}"
    with open(tmp_out, "wb") as f:
        np.savez_compressed(
            f, hands=np.stack(hands), handedness=np.stack(handed), score=score_a,
            timestamps_ms=np.asarray(stamps, np.float32), image_width=np.int32(size[0]),
            image_height=np.int32(size[1]), fps=np.float32(fps), api=np.str_(api_name(_W["model"])),
            **{k: np.str_(job[k]) for k in ("member", "split", "gloss", "participant", "asl_lex_code", "sign_type")})
    os.replace(tmp_out, out_path)
    return dict(num_frames=len(hands), frames_with_hand=int((~np.isnan(score_a)).any(axis=1).sum()))


def _safe(job: dict, out_path: str):
    try:
        return True, job, process(job, out_path)
    except Exception as e:  # logged; retried on the next run
        return False, job, f"{type(e).__name__}: {e}"


INDEX_FIELDS = ["video", "split", "gloss", "participant", "asl_lex_code", "sign_type", "num_frames",
                "frames_with_hand", "image_width", "image_height", "fps"]


def build_index(out_dir: Path) -> int:
    rows = []
    for p in sorted(out_dir.glob("*/*.npz")):
        with np.load(p, allow_pickle=False) as z:
            sc = z["score"]
            rows.append(dict(video=p.stem, split=str(z["split"]), gloss=str(z["gloss"]),
                             participant=str(z["participant"]), asl_lex_code=str(z["asl_lex_code"]),
                             sign_type=str(z["sign_type"]), num_frames=int(sc.shape[0]),
                             frames_with_hand=int((~np.isnan(sc)).any(axis=1).sum()),
                             image_width=int(z["image_width"]), image_height=int(z["image_height"]),
                             fps=float(z["fps"])))
    tmp = out_dir / "index.csv.tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, out_dir / "index.csv")
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--zip", type=Path, required=True)
    ap.add_argument("--jobs", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="only the first N jobs (speed test)")
    ap.add_argument("--log-every", type=int, default=500)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    with open(a.jobs, newline="") as f:
        jobs = sorted(csv.DictReader(f), key=lambda j: (int(j["priority"]), j["member"]))
    if a.limit:
        jobs = jobs[:a.limit]
    out = {j["member"]: a.out_dir / j["split"] / f"{Path(j['member']).stem}.npz" for j in jobs}
    if len(set(out.values())) != len(out):
        raise SystemExit("two jobs map to the same output file")
    for p in set(o.parent for o in out.values()):
        p.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if not out[j["member"]].exists()]
    tmp_dir = a.out_dir / "_tmp"
    tmp_dir.mkdir(exist_ok=True)
    log.info("%s workers=%d jobs=%d done=%d todo=%d", api_name(str(a.model)), a.workers, len(jobs),
             len(jobs) - len(todo), len(todo))
    t0, frames, hand_frames, failures, n = time.time(), 0, 0, [], 0
    fail_log = a.out_dir / f"failures_{time.strftime('%Y%m%d_%H%M%S')}.txt"
    with ProcessPoolExecutor(a.workers, initializer=_init_worker,
                             initargs=(str(a.zip), str(a.model), str(tmp_dir))) as ex:
        futs = [ex.submit(_safe, j, str(out[j["member"]])) for j in todo]
        for n, fut in enumerate(as_completed(futs), 1):
            ok, job, res = fut.result()
            if ok:
                frames += res["num_frames"]; hand_frames += res["frames_with_hand"]
            else:
                failures.append(job["member"])
                log.warning("FAILED %s: %s", job["member"], res)
                with open(fail_log, "a") as f:
                    f.write(f"{job['member']}\t{res}\n")
            if n % a.log_every == 0 or n == len(todo):
                el = time.time() - t0
                log.info("progress %d/%d (%.1f%%) failed=%d %.2f videos/s %.0f frames/s hand_frames=%.1f%% eta=%.2f h",
                         n, len(todo), 100 * n / len(todo), len(failures), n / el, frames / el,
                         100 * hand_frames / max(frames, 1), (len(todo) - n) / (n / el) / 3600)
    el = time.time() - t0
    stats = dict(videos=n - len(failures), failed=len(failures), frames=frames, hand_frame_share=hand_frames / max(frames, 1),
                 seconds=round(el, 1), frames_per_s=round(frames / max(el, 1e-9), 1), workers=a.workers)
    log.info("run summary: %s", json.dumps(stats))
    (a.out_dir / f"run_summary_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(stats, indent=1))
    log.info("index.csv: %d rows", build_index(a.out_dir))


if __name__ == "__main__":
    main()
