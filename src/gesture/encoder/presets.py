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
- ``asl_val`` / ``asl_test``: the ASL validation and test pools, 50 signs each, never trained on
  (`asl_pools`); ``asl_train``: every other ASL sign.

ASL pools are drawn by sign family, not by sign: 170 of the 918 kept glosses are variants of one
word (74 families such as CARROT1/2/3; `asl_family`), and some variants look nearly identical. So
``2 * ASL_POOL_SIZE`` families are drawn at random (``ASL_POOL_SEED``), each gives one random variant
to a pool (the first half to ``asl_val``, the rest to ``asl_test``), and the drawn families' other
variants are not trained on either: no pool sign has a near-duplicate in training or in its own pool.
"""

import re

import numpy as np

from gesture.data.datasets import ASL, ZENODO, dataset_of
from gesture.evaluation import EvalSettings

ASL_POOL_SIZE = 50
ASL_POOL_SEED = 0

_STATIC = ("Z13", "Z14", "Z15", "Z24", "Z25")
_ZENODO_HELDOUT = ("Z09", "Z10", "Z12")
_NEAR_IPN_TEST = ("Z01", "Z02", "Z03", "Z04", "Z11", "Z16", "Z17", "Z23", "Z26", "Z27")
_ZENODO_GESTURES = tuple(c for c in ZENODO.classes if c != "Z00")


def asl_family(code: str) -> str:
    """The word an ASL sign code is a variant of: trailing digits and the regional ``-CA`` removed."""
    return re.sub(r"\d+$", "", re.sub(r"-CA$", "", code))


def asl_pools(size: int = ASL_POOL_SIZE, seed: int = ASL_POOL_SEED) -> dict[str, tuple[str, ...]]:
    """``asl_train``, ``asl_val`` and ``asl_test`` sign codes (see module docstring)."""
    families: dict[str, list[str]] = {}
    for code in ASL.classes:
        if code != "A00":
            families.setdefault(asl_family(code), []).append(code)
    names = sorted(families)
    rng = np.random.default_rng(seed)
    drawn = [names[i] for i in rng.choice(len(names), 2 * size, replace=False)]
    pool = [sorted(families[f])[rng.integers(len(families[f]))] for f in drawn]
    held = set(drawn)
    return {"asl_train": tuple(c for c in ASL.classes if c != "A00" and asl_family(c) not in held),
            "asl_val": tuple(sorted(pool[:size])), "asl_test": tuple(sorted(pool[size:]))}


PRESETS: dict[str, tuple[str, ...]] = {
    **asl_pools(),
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
