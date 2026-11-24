import numpy as np
import pytest

from gesture.calibration import CalibratedDetector
from gesture.data.recording import Recording

T = 300  # frames: 10 s


def recording(video, subject, present=None):
    present = np.ones(T, bool) if present is None else present
    landmarks = np.where(present[:, None, None], 0.5, np.nan).astype(np.float32) * np.ones((T, 21, 3), np.float32)
    return Recording(video, subject, landmarks, present, np.array([[0, T]], np.int32), np.array(["NOG"]), (640, 480))


class FakeDetector:
    """Two templates; distance = per-video level (x1 and x2), or 100 where the frame has no hand."""

    def __init__(self, levels):
        self.levels = levels

    def register(self, demos):
        self.demos = demos

    def score(self, rec, ends):
        base = np.where(rec.present[ends - 1], self.levels[rec.video], 100.0)
        return base[:, None] * np.array([1.0, 2.0])


def demo_from(rec):
    return {"TUP": (rec, 0, 30), "TDN": (rec, 30, 60)}


def test_divides_by_median_on_references():
    user, ref_b, ref_c = recording("u", "A"), recording("b", "B"), recording("c", "C")
    inner = FakeDetector({"u": 3.0, "b": 1.0, "c": 3.0})
    det = CalibratedDetector(inner, [ref_b, ref_c, recording("d", "D")], num_references=2)
    det.register(demo_from(user))
    np.testing.assert_allclose(det.background, [2.0, 4.0])  # median over b's and c's steps
    ends = np.arange(2, T + 1, 2)
    np.testing.assert_allclose(det.score(user, ends), inner.score(user, ends) / [2.0, 4.0])


def test_skips_references_of_the_users_subject():
    user, own, other = recording("u", "A"), recording("own", "A"), recording("o", "B")
    det = CalibratedDetector(FakeDetector({"u": 1.0, "own": 50.0, "o": 5.0}), [own, other], num_references=1)
    det.register(demo_from(user))
    np.testing.assert_allclose(det.background, [5.0, 10.0])
    with pytest.raises(ValueError, match="only 0 references"):
        CalibratedDetector(FakeDetector({}), [own], num_references=1).register(demo_from(user))


def test_ignores_reference_steps_without_a_hand():
    present = np.ones(T, bool)
    present[: 2 * T // 3] = False  # no hand in most of the reference: its 100s would dominate the median
    ref = recording("r", "B", present)
    det = CalibratedDetector(FakeDetector({"r": 1.0}), [ref], num_references=1)
    det.register(demo_from(recording("u", "A")))
    np.testing.assert_allclose(det.background, [1.0, 2.0])
