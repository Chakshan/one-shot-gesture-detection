"""Prepare the dataset: download IPN HandS, extract it, convert every video into Recordings, verify.

Run with ``uv run prepare-data``. Each step skips work already done, so rerunning is cheap.
"""

from gesture.data import ipn_hands
from gesture.data.recording import SOURCES, list_videos, load_recording

EXPECTED_VIDEOS, EXPECTED_SUBJECTS = 200, 50


def main() -> None:
    print("Downloading")
    for archive in ipn_hands.ARCHIVES:
        ipn_hands.download(archive)
    print("Extracting")
    for archive in ipn_hands.ARCHIVES:
        ipn_hands.extract(archive)
    print("Converting")
    ipn_hands.convert()
    print("Verifying")
    verify()


def verify() -> None:
    """Load every Recording (which runs its validation) and check it against the video index."""
    videos = list_videos()
    subjects = {v.subject for v in videos}
    if len(videos) != EXPECTED_VIDEOS or len(subjects) != EXPECTED_SUBJECTS:
        raise RuntimeError(
            f"Expected {EXPECTED_VIDEOS} videos from {EXPECTED_SUBJECTS} subjects, "
            f"found {len(videos)} from {len(subjects)}"
        )
    for source in SOURCES:
        present_frames = total_frames = 0
        for info in videos:
            rec = load_recording(info.video, source)
            if rec.num_frames != info.num_frames:
                raise RuntimeError(
                    f"{info.video} ({source}): {rec.num_frames} frames, frame_counts.csv says {info.num_frames}"
                )
            present_frames += int(rec.present.sum())
            total_frames += rec.num_frames
        print(
            f"  {source:9s}: {len(videos)} recordings, {total_frames} frames, "
            f"hand present in {present_frames / total_frames:.1%}"
        )
    print("  all checks passed")


if __name__ == "__main__":
    main()
