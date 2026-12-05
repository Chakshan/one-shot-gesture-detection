"""Resumable MediaPipe Hands landmark extraction over the Porcu/Floris/Atzori (Zenodo 16040322) video zip.

Standalone: runs in a separate environment with ``mediapipe`` 0.10.14 (the legacy Hands API) and
``opencv-python-headless``, and imports nothing from ``gesture``. `gesture.data.zenodo` converts its
output into Recordings. Inputs are the record's ``hand_gesture_dataset_videos.zip`` and
``hand_gesture_timing_stats.csv``.

Usage:
  uv run --no-project --python 3.11 --with mediapipe==0.10.14 --with opencv-python-headless \
    python -I zenodo_extract.py --zip VIDEOS.zip --csv hand_gesture_timing_stats.csv --out OUTDIR [--workers N] [--limit N]

Per clip writes OUTDIR/clips/class_CC/userUU_rK.npz (atomic tmp+rename) containing:
  landmarks        float32 [T, 2, 21, 3]  normalized image coords (x, y in [0,1], z relative depth); NaN where absent
  world_landmarks  float32 [T, 2, 21, 3]  metric hand-centred coords from MediaPipe; NaN where absent
  handedness       int8    [T, 2]         0=Left, 1=Right (MediaPipe label, assumes mirrored input), -1 absent
  handedness_score float32 [T, 2]         NaN where absent
  num_hands        int8    [T]
  width, height, fps, n_frames, class_id, subject, repetition, gesture_start, gesture_end (scalars)
  member, mediapipe_version, model_complexity, min_detection_confidence, min_tracking_confidence, max_num_hands
Hand slot order is MediaPipe's output order per frame (not identity-tracked).
Existing .npz files are skipped, so re-running the same command resumes. Failures go to OUTDIR/failures.log;
progress to OUTDIR/progress.log. OUTDIR/index.csv is rebuilt from all .npz files at the end of every run.
"""
import argparse
import csv
import os
import re
import tempfile
import time
import traceback
import zipfile
from multiprocessing import Pool

MODEL_COMPLEXITY = 1
MIN_DET = 0.5
MIN_TRK = 0.5
MAX_HANDS = 2
MEMBER_RE = re.compile(r"class_(\d+)/User(\d+)_/User(\d+)_(\d)\.avi$")

_args = None


def load_timing(path):
    t = {}
    for r in csv.DictReader(open(path)):
        c, u = int(r["class"]), int(r["user"])
        for k in (1, 2, 3):
            t[(c, u, k)] = (int(float(r[f"start_frame_{k}"])), int(float(r[f"end_frame_{k}"])))
    return t


def out_path(out, c, u, k):
    return os.path.join(out, "clips", f"class_{c:02d}", f"user{u:02d}_r{k}.npz")


def process(job):
    import cv2
    import mediapipe as mp
    import numpy as np
    member, c, u, k, se = job
    dst = out_path(_args.out, c, u, k)
    t0 = time.time()
    try:
        with zipfile.ZipFile(_args.zip) as z, tempfile.NamedTemporaryFile(suffix=".avi", dir=_args.tmp) as tf:
            with z.open(member) as src:
                while True:
                    b = src.read(1 << 22)
                    if not b:
                        break
                    tf.write(b)
            tf.flush()
            cap = cv2.VideoCapture(tf.name)
            fps = cap.get(cv2.CAP_PROP_FPS)
            frames = []
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            cap.release()
        if not frames:
            raise RuntimeError("no frames decoded")
        H, W = frames[0].shape[:2]
        T = len(frames)
        lm = np.full((T, MAX_HANDS, 21, 3), np.nan, np.float32)
        wl = np.full((T, MAX_HANDS, 21, 3), np.nan, np.float32)
        hd = np.full((T, MAX_HANDS), -1, np.int8)
        hs = np.full((T, MAX_HANDS), np.nan, np.float32)
        nh = np.zeros(T, np.int8)
        # New Hands object per clip so tracking state never leaks across clips.
        with mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=MAX_HANDS,
                                      model_complexity=MODEL_COMPLEXITY,
                                      min_detection_confidence=MIN_DET,
                                      min_tracking_confidence=MIN_TRK) as hands:
            for i, f in enumerate(frames):
                res = hands.process(f)
                if not res.multi_hand_landmarks:
                    continue
                worlds = res.multi_hand_world_landmarks or [None] * len(res.multi_hand_landmarks)
                for j, (l, w, h) in enumerate(zip(res.multi_hand_landmarks, worlds, res.multi_handedness)):
                    if j >= MAX_HANDS:
                        break
                    lm[i, j] = [[q.x, q.y, q.z] for q in l.landmark]
                    if w is not None:
                        wl[i, j] = [[q.x, q.y, q.z] for q in w.landmark]
                    hd[i, j] = 1 if h.classification[0].label == "Right" else 0
                    hs[i, j] = h.classification[0].score
                    nh[i] = j + 1
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + ".tmp.npz"
        np.savez_compressed(tmp, landmarks=lm, world_landmarks=wl, handedness=hd, handedness_score=hs, num_hands=nh,
                            width=W, height=H, fps=fps, n_frames=T, class_id=c, subject=u, repetition=k,
                            gesture_start=se[0], gesture_end=se[1], member=member,
                            mediapipe_version=mp.__version__, model_complexity=MODEL_COMPLEXITY,
                            min_detection_confidence=MIN_DET, min_tracking_confidence=MIN_TRK, max_num_hands=MAX_HANDS)
        os.replace(tmp, dst)
        g = slice(se[0], se[1] + 1)
        return ("ok", member, T, float((nh > 0).mean()), float((nh[g] > 0).mean()), time.time() - t0, "")
    except Exception:
        return ("fail", member, 0, 0.0, 0.0, time.time() - t0, traceback.format_exc().replace("\n", " | "))


def init(args):
    global _args
    _args = args


def rebuild_index(out):
    import numpy as np
    rows = []
    for root, _, files in os.walk(os.path.join(out, "clips")):
        for fn in sorted(files):
            if not fn.endswith(".npz") or fn.endswith(".tmp.npz"):
                continue
            p = os.path.join(root, fn)
            d = np.load(p, allow_pickle=False)
            nh = d["num_hands"]; s, e = int(d["gesture_start"]), int(d["gesture_end"])
            rows.append(dict(path=os.path.relpath(p, out), class_id=int(d["class_id"]), subject=int(d["subject"]),
                             repetition=int(d["repetition"]), n_frames=int(d["n_frames"]), fps=float(d["fps"]),
                             width=int(d["width"]), height=int(d["height"]), gesture_start=s, gesture_end=e,
                             det_rate_clip=round(float((nh > 0).mean()), 4),
                             det_rate_gesture=round(float((nh[s:e + 1] > 0).mean()), 4),
                             two_hand_frac_gesture=round(float((nh[s:e + 1] >= 2).mean()), 4),
                             member=str(d["member"])))
    rows.sort(key=lambda r: (r["class_id"], r["subject"], r["repetition"]))
    tmp = os.path.join(out, "index.csv.tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["path"])
        w.writeheader(); w.writerows(rows)
    os.replace(tmp, os.path.join(out, "index.csv"))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True); ap.add_argument("--csv", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--limit", type=int, default=0, help="process at most N pending clips (for testing)")
    ap.add_argument("--tmp", default=None, help="temp dir for extracted .avi (default OUTDIR/tmp)")
    args = ap.parse_args()
    args.tmp = args.tmp or os.path.join(args.out, "tmp")
    os.makedirs(args.tmp, exist_ok=True)
    timing = load_timing(args.csv)
    jobs = []
    with zipfile.ZipFile(args.zip) as z:
        for n in z.namelist():
            m = MEMBER_RE.search(n)
            if not m:
                continue
            c, u, u2, k = (int(g) for g in m.groups())
            assert u == u2, n
            if os.path.exists(out_path(args.out, c, u, k)):
                continue
            jobs.append((n, c, u, k, timing[(c, u, k)]))
    jobs.sort(key=lambda j: (j[1], j[2], j[3]))
    if args.limit:
        jobs = jobs[:args.limit]
    log = open(os.path.join(args.out, "progress.log"), "a")
    flog = open(os.path.join(args.out, "failures.log"), "a")
    print(f"{time.strftime('%F %T')} start pending={len(jobs)} workers={args.workers}", file=log, flush=True)
    t0 = time.time(); done = fails = 0
    with Pool(args.workers, initializer=init, initargs=(args,)) as pool:
        for st, member, T, dc, dg, dt, err in pool.imap_unordered(process, jobs):
            done += 1
            if st == "ok":
                line = f"{time.strftime('%F %T')} ok {done}/{len(jobs)} {member} T={T} det_clip={dc:.2f} det_gesture={dg:.2f} {dt:.1f}s"
            else:
                fails += 1
                line = f"{time.strftime('%F %T')} FAIL {done}/{len(jobs)} {member} {err}"
                print(line, file=flog, flush=True)
            print(line, file=log, flush=True); print(line, flush=True)
    rows = rebuild_index(args.out)
    summ = f"{time.strftime('%F %T')} end processed={done} failures={fails} total_npz={len(rows)} elapsed={time.time() - t0:.0f}s"
    print(summ, file=log, flush=True); print(summ)


if __name__ == "__main__":
    main()
