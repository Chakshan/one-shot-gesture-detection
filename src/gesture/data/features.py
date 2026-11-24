"""Model input: fixed-length windows of per-frame hand features cut from a Recording.

A window covers the last ``seconds`` of video before frame ``end`` and is resampled to
`WINDOW_FRAMES` frames, so gestures of different durations can be compared at a common length by
choosing ``seconds`` (DTW and the encoder take it from the demo's duration).

Resampling picks the nearest real frame instead of interpolating: blending a frame with a hand and
one without has no sensible answer, and with nearest-frame picking each window frame's mask bit is
simply whether that frame had a hand. The timing error is at most half the frame spacing (under
50 ms for a 3 s window), likely below MediaPipe's own jitter; interpolation is a possible ablation.
Frames before the start of the video count as frames without a hand.

Per-frame features (`NUM_FEATURES` = 44), all computed after converting normalized x, y to
pixels so that both axes share a unit (otherwise a finger would look 33% longer pointing up than
sideways in a 4:3 image). Every feature is then a ratio of pixel lengths, hence independent of
image resolution, aspect ratio and distance to the camera. z is dropped: IPN HandS did not verify
it, and the corrected source still carries MediaPipe's uncorrected z.

    [0:40]  shape: landmarks 1..20 minus the wrist, divided by hand size, as (x, y) pairs. The
            wrist itself (always 0, 0) is omitted.
    [40:42] movement: wrist minus the reference frame's wrist, divided by the reference hand size.
    [42]    size change: log(hand size / reference hand size), clipped to +-`MAX_LOG_SIZE_CHANGE`.
    [43]    presence: 1 if the frame has a hand, else 0. All other features are 0 in such frames.

The reference frame is the first frame of the window that has a hand (the milestone said "the
window's first frame", which may have no hand). A window with no hand at all is all zeros.
"""

import numpy as np

from gesture.config import FPS, IMAGE_HEIGHT, IMAGE_WIDTH
from gesture.data.recording import Recording

WINDOW_FRAMES = 32
NUM_FEATURES = 44
MOVEMENT = slice(40, 42)  # feature columns of the wrist movement (see module docstring)
MAX_LOG_SIZE_CHANGE = 1.0  # about a 2.7x change in apparent hand size

WRIST = 0
PALM_SEGMENTS = ((0, 9), (5, 17), (0, 5), (0, 17))
"""Landmark pairs whose longest 2D length defines hand size: wrist to middle knuckle, index to
pinky knuckle, wrist to index knuckle, wrist to pinky knuckle. Fingers are excluded because they bend."""


def hand_size(xy_px: np.ndarray) -> np.ndarray:
    """Apparent hand size in pixels: the longest 2D length among the `PALM_SEGMENTS`.

    Args:
        xy_px: ``[..., 21, 2]`` landmark positions in pixels.

    Returns:
        ``[...]`` sizes (NaN where the landmarks are NaN).

    A single bone collapses when it points at the camera. The palm is roughly flat and rigid, and
    a flat shape always keeps some in-plane direction parallel to the image at full length (e.g.
    index-to-pinky when the fingers point at the camera), so the longest of several palm segments
    running in different directions stays near the true size.

    Evidence (raw MediaPipe, all gesture frames with a hand, size compared with its per-video
    median): the single wrist-to-middle-knuckle bone fell below half its median in 4.50% of frames;
    this palm max in 0.59%. The same bone in 3D (with z) gave 0.83%, the palm max in 3D 0.31%. The
    corrected landmarks show the same pattern (3.41% vs 0.71%), so the collapses are real hand
    tilt, not tracking noise. 2D was chosen to avoid relying on unverified z.
    """
    lengths = [np.linalg.norm(xy_px[..., b, :] - xy_px[..., a, :], axis=-1) for a, b in PALM_SEGMENTS]
    return np.max(lengths, axis=0)


def window_frame_indices(ends: np.ndarray, seconds: float, fps: float = FPS) -> np.ndarray:
    """Frame indices sampled for windows ending before each of ``ends``.

    Each window spans the ``round(seconds * fps)`` frames ``[end - span, end)``; its
    `WINDOW_FRAMES` samples are evenly spaced from the first to the last of those frames, so the
    newest frame (``end - 1``) is always included. Indices can be negative (before the video).

    Returns:
        int ``[N, WINDOW_FRAMES]``.
    """
    ends = np.asarray(ends).reshape(-1)
    span = round(seconds * fps)
    offsets = np.rint(np.linspace(-span, -1, WINDOW_FRAMES)).astype(np.int64)
    return ends[:, None] + offsets[None, :]


def windows(
    rec: Recording,
    ends: np.ndarray,
    seconds: float,
    image_size: tuple[int, int] = (IMAGE_WIDTH, IMAGE_HEIGHT),
) -> tuple[np.ndarray, np.ndarray]:
    """Feature windows of ``rec`` ending before each frame in ``ends``.

    Args:
        rec: Source Recording.
        ends: ``[N]`` exclusive end frames, each in ``[1, rec.num_frames]``. The window for ``end``
            sees frames up to ``end - 1`` only, as a live system would.
        seconds: Window duration.
        image_size: ``(width, height)`` of the video the landmarks were normalized by.

    Returns:
        ``features`` float32 ``[N, WINDOW_FRAMES, NUM_FEATURES]`` and ``mask`` bool
        ``[N, WINDOW_FRAMES]`` (True where the frame has a hand).
    """
    ends = np.asarray(ends).reshape(-1)
    if len(ends) and (ends.min() < 1 or ends.max() > rec.num_frames):
        raise ValueError(f"ends must lie in [1, {rec.num_frames}]")
    idx = window_frame_indices(ends, seconds)
    mask = (idx >= 0) & rec.present[np.maximum(idx, 0)]
    xy = rec.landmarks[np.maximum(idx, 0), :, :2] * np.array(image_size, np.float32)  # [N, W, 21, 2]

    size = hand_size(xy)  # [N, W]
    wrist = xy[:, :, WRIST, :]  # [N, W, 2]
    shape = (xy[:, :, WRIST + 1 :, :] - wrist[:, :, None, :]) / size[:, :, None, None]

    rows = np.arange(len(ends))
    ref = np.argmax(mask, axis=1)  # first frame with a hand (0 for empty windows, which are zeroed below)
    ref_wrist, ref_size = wrist[rows, ref], size[rows, ref]
    movement = (wrist - ref_wrist[:, None, :]) / ref_size[:, None, None]
    size_change = np.clip(np.log(size / ref_size[:, None]), -MAX_LOG_SIZE_CHANGE, MAX_LOG_SIZE_CHANGE)

    features = np.concatenate(
        [
            shape.reshape(len(ends), WINDOW_FRAMES, -1),
            movement,
            size_change[:, :, None],
            np.ones((len(ends), WINDOW_FRAMES, 1), np.float32),
        ],
        axis=-1,
    ).astype(np.float32)
    features[~mask] = 0.0
    if not np.isfinite(features).all():
        raise ValueError(f"{rec.video}: non-finite features (degenerate hand landmarks?)")
    return features, mask
