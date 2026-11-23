"""Per-template score calibration, for any `gesture.evaluation.Detector`.

One threshold is shared by all templates, but raw distances are not on one scale: some templates
sit close to most video, others far from it. `CalibratedDetector` divides each template's
distances by ``b_k``, the template's median distance to reference video of other people, so a
score of 1.0 means "as close as typical background" for every template. Reference video plays
the role of a fixed background bank shipped with a live system: the user records nothing extra.

Reference steps are filtered by the shared no-hand rule (``min_recent_presence``), so ``b_k`` is
measured on the kind of steps that may fire. Instances of the template's own gesture in the
reference video are not excluded: a live system could not label a user-defined gesture there,
and they are a small share of the footage, which the median tolerates.

Evidence (DTW, threshold tuned on training subjects, test subjects): uncalibrated F1 0.637 at
0.78 false positives per minute, with TUP and OP2 causing 242 of 278 false positives (one
threshold too loose for them, too tight for TDN and TRT); calibrated with 1 / 2 / 4 references
F1 0.722 / 0.746 / 0.745 at 0.40 / 0.44 / 0.29 false positives per minute. 4 references are the
default: same F1 as 2, a third fewer false positives.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from gesture.config import DATA_DIR
from gesture.data.recording import Recording, Source, list_videos, load_recording
from gesture.evaluation import Demo, Detector, EvalSettings, recent_presence

NUM_REFERENCES = 4


def reference_recordings(source: Source = "raw", data_dir: Path = DATA_DIR) -> list[Recording]:
    """First video (by name) of each training subject, in subject order."""
    first: dict[str, str] = {}
    for v in sorted(list_videos(data_dir), key=lambda v: v.video):
        if v.split == "train":
            first.setdefault(v.subject, v.video)
    return [load_recording(first[s], source, data_dir) for s in sorted(first)]


class CalibratedDetector:
    """`Detector` returning ``inner``'s distances divided by each template's median on references.

    Args:
        inner: Detector to calibrate.
        references: Candidate reference recordings, used in order.
        num_references: How many references to use: the first ones whose subject is not the
            demos' subject.
        settings: Supplies the no-hand rule applied to reference steps.
    """

    def __init__(self, inner: Detector, references: Sequence[Recording], num_references: int = NUM_REFERENCES,
                 settings: EvalSettings = EvalSettings()) -> None:
        self.inner = inner
        self.references = references
        self.num_references = num_references
        self.settings = settings
        self.background = np.empty(0)

    def register(self, demos: Mapping[str, Demo]) -> None:
        self.inner.register(demos)
        users = {rec.subject for rec, _, _ in demos.values()}
        refs = [r for r in self.references if r.subject not in users][: self.num_references]
        if len(refs) < self.num_references:
            raise ValueError(f"only {len(refs)} references from other subjects, need {self.num_references}")
        s = self.settings
        rows = []
        for ref in refs:
            ends = np.arange(s.score_stride, ref.num_frames + 1, s.score_stride)
            hand = recent_presence(ref, ends, s.recent_window_s) >= s.min_recent_presence
            rows.append(np.asarray(self.inner.score(ref, ends))[hand])
        self.background = np.median(np.concatenate(rows), axis=0)
        if not (np.isfinite(self.background) & (self.background > 0)).all():
            raise ValueError(f"background levels must be positive and finite, got {self.background}")

    def score(self, rec: Recording, ends: np.ndarray) -> np.ndarray:
        return np.asarray(self.inner.score(rec, ends)) / self.background
