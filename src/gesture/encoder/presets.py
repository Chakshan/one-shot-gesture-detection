"""Named gesture lists for encoder runs and evaluation sets (``--gestures asl_train+ipn12``).

Codes are from `gesture.data.datasets`; ``a+b`` is the union of two presets.

- ``asl_train``: every ASL sign not in a pool; ``asl_val`` / ``asl_test``: the ASL validation and
  test pools, 50 signs each, never trained on (`asl_pools`).
- ``asl_all``: every ASL sign, pools included; only for ``--asl-split clips``
  (`gesture.encoder.splits`), which keeps the evaluation clips out of training instead.
- ``ipn12``: IPN's gestures without pointing (pointing has no consistent motion and an arbitrary
  extent, so it is never a gesture class).
- ``zenodo``: every Zenodo gesture.
- ``jester``: Jester's gestures minus those that are also IPN evaluation gestures (`JESTER_HELD_OUT`)
  and its two non-gesture classes: 17 classes. IPN's 12 then stay unseen gestures; Zenodo's
  vocabulary (NVGesture's) overlaps Jester's, so with ``jester`` in training Zenodo measures transfer
  to new people and a new camera, not to unseen gestures.

ASL pools are drawn by sign family, not by sign: 170 of the 918 kept glosses are variants of one
word (74 families such as CARROT1/2/3; `asl_family`), and some variants look nearly identical. So
``2 * ASL_POOL_SIZE`` families are drawn at random (``ASL_POOL_SEED``), each gives one random variant
to a pool (the first half to ``asl_val``, the rest to ``asl_test``), and the drawn families' other
variants are not trained on either: no pool sign has a near-duplicate in training or in its own pool.
"""

import re

import numpy as np

from gesture.data.datasets import ASL, IPN, JESTER, ZENODO, dataset_of, jester_code

ASL_POOL_SIZE = 50
ASL_POOL_SEED = 0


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


JESTER_HELD_OUT = tuple(jester_code(label) for label in (
    # IPN's throws (TUP, TDN, TLT, TRT) are swipes of the whole hand.
    "Swiping Left", "Swiping Right", "Swiping Down", "Swiping Up",
    # IPN's zoom in / out (ZIN, ZOT).
    "Zooming In With Full Hand", "Zooming Out With Full Hand", "Zooming In With Two Fingers",
    "Zooming Out With Two Fingers",
    # Not gestures.
    "No gesture", "Doing other things"))
"""Jester classes never trained on: IPN evaluation gestures under another name, and non-gestures."""

PRESETS: dict[str, tuple[str, ...]] = {
    **asl_pools(),
    "asl_all": tuple(c for c in ASL.classes if c != "A00"),
    "ipn12": tuple(c for c in IPN.classes if c not in ("NOG", "P1F", "P2F")),
    "zenodo": tuple(c for c in ZENODO.classes if c != "Z00"),
    "jester": tuple(c for c in JESTER.classes if c != "J00" and c not in JESTER_HELD_OUT),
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
