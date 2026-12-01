"""Prepare the datasets: download and extract IPN HandS, convert every dataset into Recordings, verify.

Run with ``uv run prepare-data``. Each step skips work already done, so rerunning is cheap; to
rebuild after changing a conversion, delete that dataset's ``processed/`` directory. Zenodo, ASL and
Jester have no download step: their landmarks are extracted from the videos separately (see
`gesture.data.zenodo`, `gesture.data.asl`, `gesture.data.jester_extract`) and converted only if
``data/<dataset>/extracted/`` exists.
"""

from gesture.data import asl, ipn_hands, jester, zenodo
from gesture.data.datasets import ASL, IPN, JESTER, ZENODO, Dataset
from gesture.data.recording import list_videos, load_recording

EXPECTED = {"ipn": (200, 50), "zenodo": (1701, 21), "asl": (27987, 51), "jester": (71893, 71893)}  # videos, subjects (ASL: P13 has no one-handed clip left; Jester: one subject per clip)


def main() -> None:
    print("IPN: downloading")
    for archive in ipn_hands.ARCHIVES:
        ipn_hands.download(archive)
    print("IPN: extracting")
    for archive in ipn_hands.ARCHIVES:
        ipn_hands.extract(archive)
    print("IPN: converting")
    ipn_hands.convert()
    verify(IPN)
    for dataset, module in ((ZENODO, zenodo), (ASL, asl), (JESTER, jester)):
        if (dataset.data_dir / "extracted").exists():
            print(f"{dataset.name}: converting")
            module.convert()
            verify(dataset)
        else:
            print(f"{dataset.name}: skipped (no {dataset.data_dir / 'extracted'})")


def verify(dataset: Dataset) -> None:
    """Load every Recording (which runs its validation) and check it against the video index."""
    videos = list_videos(dataset.data_dir)
    subjects = {v.subject for v in videos}
    expected_videos, expected_subjects = EXPECTED[dataset.name]
    if len(videos) != expected_videos or len(subjects) != expected_subjects:
        raise RuntimeError(f"{dataset.name}: expected {expected_videos} videos from {expected_subjects} subjects, "
                           f"found {len(videos)} from {len(subjects)}")
    for source in dataset.sources:
        present_frames = total_frames = 0
        for info in videos:
            rec = load_recording(info.video, source, dataset.data_dir)
            if rec.num_frames != info.num_frames:
                raise RuntimeError(f"{info.video} ({source}): {rec.num_frames} frames, index says {info.num_frames}")
            unknown = set(rec.labels) - set(dataset.classes)
            if unknown:
                raise RuntimeError(f"{info.video} ({source}): labels {sorted(unknown)} not in {dataset.name}'s classes")
            present_frames += int(rec.present.sum())
            total_frames += rec.num_frames
        print(f"  {dataset.name} {source:9s}: {len(videos)} recordings, {total_frames} frames, "
              f"hand present in {present_frames / total_frames:.1%}")
    print("  all checks passed")


if __name__ == "__main__":
    main()
