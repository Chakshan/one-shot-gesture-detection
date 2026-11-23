"""Nearest-template DTW baseline.

Each registered gesture's template is the feature window of its demonstration (`windows` over the
demo's duration d, capped at ``max_template_s`` so long holds do not delay detection). At every
scored frame, stream windows of d times each of ``scales`` end at that frame; each is aligned with
the template by dynamic time warping and the smallest distance over scales is the gesture's score.
Template and stream windows use the same features as the learned encoder, so the comparison
between the two methods is about the method, not the inputs.

Result (test subjects, threshold tuned on training subjects, shared presence rules of
`gesture.evaluation`, scores calibrated by `gesture.calibration` with 4 references): precision
0.83, recall 0.67, F1 0.745, 0.29 false positives per minute. Uncalibrated: 0.64 / 0.64 / 0.64 /
0.78. The milestone's DTW reported 0.74 / 0.57 / 0.64 / 0.44.

Design choices:

- One window of the demo's length (``scales`` = 1.0; measured before calibration). Five lengths relative to the demo,
  d x {0.5, 0.75, 1, 1.25, 1.5} (2x faster to 1.5x slower), reached the same F1 (0.64; training F1
  0.613 vs 0.618 for one window) at a stricter threshold, while scoring 5x slower: extra lengths
  help true gestures and background alike, and the tuned threshold cancels the gain. One window
  suffices partly because demo and streams come from the same person: same-gesture durations
  differ by at most 1.25x for 56% of same-person pairs (39% across people); the band and noisy
  annotated boundaries plausibly cover much of the rest. Lengths are relative to the demo rather
  than fixed seconds so that, if more are added, they cover speed differences evenly.
- Standard DTW (both ends aligned) with a Sakoe-Chiba band of ``band`` (25% of the window: frame i
  may only align with frames within 8 of i), which rules out degenerate alignments. Open-begin DTW
  on one long window was considered and rejected as more complex: its stream window would need
  more frames to keep the template's frame rate, and the window-relative movement features would
  be offset by any hand motion in the lead-in before the gesture.
- Frame cost: Euclidean distance over all 44 features. Shape makes up ~95% of the distance, but on
  held-out gestures (training subjects, frame-by-frame without alignment) it also separated
  gestures best: distance between different gestures / same gesture was 2.17 for shape vs 1.72 for
  movement and 1.07 for log size, so no reweighting.
- Normalization: the ``symmetric2`` step pattern (diagonal steps count the cell twice) divided by
  ``n + m``, the standard normalizable DTW (an average cost per aligned frame pair in which
  diagonal steps weigh as much as a horizontal plus a vertical step). Matches `dtw-python`'s
  ``normalizedDistance``, which the tests use as a reference.

Run ``uv run python -m gesture.dtw`` to tune the threshold on training subjects and evaluate on
test subjects.
"""

import sys
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from gesture.calibration import NUM_REFERENCES, CalibratedDetector, reference_recordings
from gesture.config import FPS
from gesture.data.features import windows
from gesture.data.recording import Recording
from gesture.evaluation import Demo, EvalSettings, evaluate, run_detector, split_subjects


@dataclass(frozen=True)
class DTWSettings:
    """DTW baseline settings (rationale in the module docstring).

    Attributes:
        scales: Stream window lengths, as multiples of the demo's duration.
        band: Sakoe-Chiba half-width as a fraction of the window length.
        max_template_s: Demos longer than this are cut to their last ``max_template_s`` seconds.
    """

    scales: tuple[float, ...] = (1.0,)
    band: float = 0.25
    max_template_s: float = 3.0


def dtw_distance(x: np.ndarray, y: np.ndarray, band: float = DTWSettings.band) -> np.ndarray:
    """Normalized DTW distance between each of ``N`` sequences and one template.

    Args:
        x: ``[N, n, F]`` sequences.
        y: ``[m, F]`` template.
        band: Sakoe-Chiba half-width as a fraction of ``max(n, m)``: cell ``(i, j)`` is allowed
            only if ``|i - j| <= int(band * max(n, m))``.

    Returns:
        ``[N]`` distances: accumulated ``symmetric2`` cost divided by ``n + m``.
    """
    num, n, _ = x.shape
    m = len(y)
    radius = int(band * max(n, m))
    sq = (x**2).sum(-1)[:, :, None] + (y**2).sum(-1)[None, None, :] - 2 * np.einsum("nif,jf->nij", x, y)
    cost = np.sqrt(np.maximum(sq, 0.0))  # [N, n, m] Euclidean frame distances
    acc = np.full((num, n, m), np.inf)
    for i in range(n):
        for j in range(max(0, i - radius), min(m, i + radius + 1)):
            c = cost[:, i, j]
            if i == 0 and j == 0:
                acc[:, 0, 0] = c
                continue
            best = np.full(num, np.inf)
            if i > 0 and j > 0:
                best = np.minimum(best, acc[:, i - 1, j - 1] + 2 * c)
            if i > 0:
                best = np.minimum(best, acc[:, i - 1, j] + c)
            if j > 0:
                best = np.minimum(best, acc[:, i, j - 1] + c)
            acc[:, i, j] = best
    return acc[:, n - 1, m - 1] / (n + m)


class DTWDetector:
    """`gesture.evaluation.Detector` using nearest-template DTW (see module docstring)."""

    def __init__(self, settings: DTWSettings = DTWSettings()) -> None:
        self.settings = settings
        self.templates: list[tuple[float, np.ndarray]] = []

    def register(self, demos: Mapping[str, Demo]) -> None:
        self.templates = []
        for rec, start, end in demos.values():
            duration = min((end - start) / FPS, self.settings.max_template_s)
            feats, _ = windows(rec, np.array([end]), duration)
            self.templates.append((duration, feats[0]))

    def score(self, rec: Recording, ends: np.ndarray) -> np.ndarray:
        distances = np.empty((len(ends), len(self.templates)))
        for k, (duration, template) in enumerate(self.templates):
            per_scale = [
                dtw_distance(windows(rec, ends, duration * s)[0], template, self.settings.band)
                for s in self.settings.scales
            ]
            distances[:, k] = np.min(per_scale, axis=0)
        return distances


def main(settings: DTWSettings = DTWSettings(), eval_settings: EvalSettings = EvalSettings(),
         num_references: int = NUM_REFERENCES) -> None:
    """Choose one threshold maximizing F1 on training subjects, then evaluate test subjects."""
    sys.stdout.reconfigure(line_buffering=True)  # show progress even when output goes to a file
    print(f"{settings}\n{eval_settings}\nnum_references={num_references}")
    detector = CalibratedDetector(DTWDetector(settings), reference_recordings(), num_references, eval_settings)
    print("Scoring training subjects")
    train = run_detector(detector, split_subjects("train"), eval_settings)
    row_min = np.concatenate([s.distances.min(axis=1) for s in train])
    candidates = np.quantile(row_min[np.isfinite(row_min)], np.linspace(0, 0.5, 201))
    f1s = [evaluate(train, tau).f1 for tau in candidates]
    tau = float(candidates[int(np.argmax(f1s))])
    print(f"  tau = {tau:.4f} (train F1 {max(f1s):.3f})")

    print("Scoring test subjects")
    test = run_detector(detector, split_subjects("test"), eval_settings)
    r = evaluate(test, tau)
    print(f"  precision {r.precision:.2f}  recall {r.recall:.2f}  F1 {r.f1:.2f}  "
          f"FP/min {r.false_positives_per_minute:.2f}  ({r.true_positives} TP, {r.false_positives} FP, "
          f"{r.misses} missed, {r.minutes:.0f} min)")
    print(f"  timing (s after gesture end): median {np.median(r.timing_s):+.2f}, "
          f"10-90% [{np.percentile(r.timing_s, 10):+.2f}, {np.percentile(r.timing_s, 90):+.2f}]")
    for code in eval_settings.gestures:
        g = evaluate(test, tau, gesture=code)
        print(f"  {code}: precision {g.precision:.2f}  recall {g.recall:.2f}")


if __name__ == "__main__":
    main()
