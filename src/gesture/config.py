"""Project-wide data/benchmark locations and properties of the IPN Hand recordings."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
IPN_DIR = DATA_DIR / "ipn"  # each dataset keeps the same layout under its own folder
ZENODO_DIR = DATA_DIR / "zenodo"
ASL_DIR = DATA_DIR / "asl"
JESTER_DIR = DATA_DIR / "jester"

ASL_DETECTION_BENCHMARK = REPO_ROOT / "benchmarks" / "asl_detection"
ASL_SOURCE_SPLITS = ASL_DETECTION_BENCHMARK / "source_splits"
ASL_VALIDATION_METADATA = ASL_DETECTION_BENCHMARK / "validation"
ASL_DETECTION_RUNS = REPO_ROOT / "runs" / "asl_detection"
ASL_VALIDATION_STREAMS = ASL_DETECTION_RUNS / "validation" / "streams"
ASL_PILOT_STREAMS = ASL_DETECTION_RUNS / "archive" / "validation_pilot" / "suite_s0"

# IPN Hand videos are 640x480 at 30 fps; IPN HandS landmarks are indexed on frames extracted at 30 fps.
FPS = 30
IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480

NUM_LANDMARKS = 21  # MediaPipe hand keypoints
LANDMARK_DIMS = 3  # (x, y, z); x, y normalized by image size, z is MediaPipe's relative depth
