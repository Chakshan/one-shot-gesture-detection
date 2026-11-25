"""Named gesture lists for encoder runs, so a run is reproducible by name (``--gestures zenodo_strict+ipn7``).

Codes are from `gesture.data.datasets`; ``a+b`` is the union of two presets.

- ``ipn7``: IPN's 7 non-evaluated, non-pointing gestures (pointing has no consistent motion and an
  arbitrary extent, so it is never a gesture class).
- ``zenodo_strict``: Zenodo classes that resemble no evaluated gesture. Excluded:
  near-copies of the IPN test gestures (TUP: Z03, Z16; TDN: Z04, Z17; TLT: Z01, Z26; TRT: Z02, Z27;
  OP2: Z11, Z23), static holds (Z13-Z15, Z24, Z25: up to 3 s of one pose, and in 65-71% of clips
  the labelled end is just where the recording stops, so there is no meaningful moment to fire;
  same reasoning as for IPN's pointing), and the Zenodo validation gestures below. Still varied:
  two-finger moves in four directions (Z05-Z08), push and pull (Z18, Z19, Z22), finger circles
  (Z20, Z21); Z19 rotates the hand +75 deg (TDN +84 deg), Z05/Z06 about +-25 deg.
- ``zenodo_lenient``: every Zenodo class except static holds and the validation gestures; the
  ablation that includes the near-copies ("near" generalization).
- ``heldout``: gestures never trained on, scored by every run: the IPN test gestures, plus three
  "far" Zenodo classes (no sibling in training: Z09 click index, Z10 call someone, Z12 wave). The
  Zenodo ones separate a dataset gap (Zenodo held-out fine, IPN held-out poor) from not generalizing
  to new gestures at all (both poor), and they never touch the IPN test gestures' labels.
"""

from gesture.data.datasets import ZENODO, dataset_of
from gesture.evaluation import EvalSettings

_STATIC = ("Z13", "Z14", "Z15", "Z24", "Z25")
_ZENODO_HELDOUT = ("Z09", "Z10", "Z12")
_NEAR_IPN_TEST = ("Z01", "Z02", "Z03", "Z04", "Z11", "Z16", "Z17", "Z23", "Z26", "Z27")
_ZENODO_GESTURES = tuple(c for c in ZENODO.classes if c != "Z00")

PRESETS: dict[str, tuple[str, ...]] = {
    "ipn7": ("C1F", "C2F", "2C1", "2C2", "ZIN", "ZOT", "GRB"),
    "zenodo_strict": tuple(c for c in _ZENODO_GESTURES if c not in _STATIC + _ZENODO_HELDOUT + _NEAR_IPN_TEST),
    "zenodo_lenient": tuple(c for c in _ZENODO_GESTURES if c not in _STATIC + _ZENODO_HELDOUT),
    "ipn_test": EvalSettings().gestures,
    "heldout": EvalSettings().gestures + _ZENODO_HELDOUT,
}


def gestures(spec: str) -> tuple[str, ...]:
    """Codes of ``spec``: a preset name, or several joined by ``+`` (order kept, duplicates dropped)."""
    codes: list[str] = []
    for name in spec.split("+"):
        if name not in PRESETS:
            raise ValueError(f"unknown gesture preset {name!r}; known: {sorted(PRESETS)}")
        codes += [c for c in PRESETS[name] if c not in codes]
    for code in codes:
        dataset_of(code)  # raises for unknown codes
    return tuple(codes)
