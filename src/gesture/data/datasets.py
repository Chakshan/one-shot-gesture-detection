"""The datasets we read, and the class codes each one labels its segments with.

A segment's label is its code (`gesture.data.recording.Recording.labels`), so a saved file never
depends on the order of any table here. Codes are unique across datasets, so a code also says
which dataset it comes from (`dataset_of`). Each dataset keeps the same file layout under its own
``data_dir`` (``processed/<source>/<video>.npz`` and ``processed/videos.csv``), so every reader
that takes a ``data_dir`` works on any of them.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from gesture.config import ASL_DIR, IPN_DIR, ZENODO_DIR
from gesture.data.recording import Source


@dataclass(frozen=True)
class Dataset:
    """Attributes:
    name: Short name, e.g. ``"ipn"``.
    data_dir: Root of the dataset's files.
    classes: Code -> description, in the dataset's own order.
    background: Code of segments that may supply background windows (deliberate non-gesture
        footage), or None if the dataset has none.
    sources: Landmark sources prepared for it.
    """

    name: str
    data_dir: Path
    classes: Mapping[str, str]
    background: str | None
    sources: tuple[Source, ...]


IPN = Dataset(
    "ipn",
    IPN_DIR,
    # Order and descriptions of IPN HandS ``annotations/classes.txt``, whose ids index this order
    # (checked on conversion by `gesture.data.ipn_hands.convert`).
    {"NOG": "Non-gesture", "P1F": "Pointing with one finger", "P2F": "Pointing with two fingers",
     "C1F": "Click with one finger", "C2F": "Click with two fingers", "TUP": "Throw up", "TDN": "Throw down",
     "TLT": "Throw left", "TRT": "Throw right", "OP2": "Open twice", "2C1": "Double click with one finger",
     "2C2": "Double click with two fingers", "ZIN": "Zoom in", "ZOT": "Zoom out", "GRB": "Grab"},
    background="NOG",
    sources=("raw", "corrected"),
)

ZENODO = Dataset(
    "zenodo",
    ZENODO_DIR,
    # Zenodo record 16040322 (Porcu, Floris, Atzori; CC BY 4.0) names its classes only class_01 ..
    # class_27. Descriptions are our reading of contact sheets from 37 clips: classes 1-25 match
    # NVGesture's vocabulary in order (9 and 10 medium confidence); 26 and 27 are not NVGesture.
    # Directions are the subject's (videos are not mirrored, like IPN's). Z00 is ours: the frames
    # around the gesture, mostly the hand entering, resting out of view or leaving (hand present in
    # about half; it rises about 1 hand size before the gesture), so it is not background.
    {"Z00": "Idle: hand entering, resting or leaving", "Z01": "Move hand left", "Z02": "Move hand right",
     "Z03": "Move hand up", "Z04": "Move hand down (palm flips down)", "Z05": "Move two fingers left",
     "Z06": "Move two fingers right", "Z07": "Move two fingers up", "Z08": "Move two fingers down",
     "Z09": "Click index finger", "Z10": "Call someone (palm-up flaps)", "Z11": "Open hand",
     "Z12": "Shaking hand (wave)", "Z13": "Show index finger (static)", "Z14": "Show two fingers (static)",
     "Z15": "Show three fingers (static)", "Z16": "Push hand up", "Z17": "Push hand down",
     "Z18": "Push hand out (toward camera)", "Z19": "Pull hand in", "Z20": "Rotate fingers clockwise",
     "Z21": "Rotate fingers counter-clockwise", "Z22": "Push two fingers away", "Z23": "Close hand two times",
     "Z24": "Thumb up (static)", "Z25": "Okay sign (static)", "Z26": "Thumb-left swipe",
     "Z27": "Thumb-right swipe"},
    background=None,
    sources=("raw",),
)

ASL = Dataset(
    "asl",
    ASL_DIR,
    # ASL Citizen's one-handed signs, minus those its signers sign with two hands (`gesture.data.asl`),
    # one class per gloss, in the sorted order of ``asl_glosses.txt``. A00 is ours, like Zenodo's Z00:
    # the frames before the first and after the last frame with a hand.
    {"A00": "Idle: before the first or after the last frame with a hand",
     **{f"A_{g}": g for g in (Path(__file__).parent / "asl_glosses.txt").read_text().split()}},
    background=None,
    sources=("raw",),
)

DATASETS: dict[str, Dataset] = {d.name: d for d in (IPN, ZENODO, ASL)}
ALL_CODES: tuple[str, ...] = tuple(code for d in DATASETS.values() for code in d.classes)
if len(set(ALL_CODES)) != len(ALL_CODES):
    raise RuntimeError("class codes must be unique across datasets")
_DATASET_OF = {code: d for d in DATASETS.values() for code in d.classes}
BACKGROUND_CODES: frozenset[str] = frozenset(d.background for d in DATASETS.values() if d.background)


def dataset_dir(name: str, data_dirs: Mapping[str, Path] | None = None) -> Path:
    """Folder of dataset ``name``: ``data_dirs[name]`` if given (tests use temporary folders), else the table's."""
    return Path(data_dirs[name]) if data_dirs and name in data_dirs else DATASETS[name].data_dir


def datasets_of(codes) -> list[str]:
    """Names of the datasets defining any of ``codes``, in table order."""
    names = {dataset_of(c).name for c in codes}
    return [name for name in DATASETS if name in names]


def dataset_of(code: str) -> Dataset:
    """The dataset that defines ``code``."""
    try:
        return _DATASET_OF[code]
    except KeyError:
        raise ValueError(f"unknown class code {code!r}") from None
