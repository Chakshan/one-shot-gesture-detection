"""Metadata filenames shared by synthetic generation, evaluation and previews."""

from pathlib import Path

CASE_MANIFEST = "case_manifest.json"
STREAM_ANNOTATIONS = "stream_annotations.csv"


def case_metadata_paths(directory: Path) -> tuple[Path, Path]:
    """Locate a case's manifest and annotations, accepting the original filenames.

    Prefer the new pair whenever either new file exists. A partially renamed case
    therefore fails when opened instead of silently mixing old and new metadata.
    Legacy files remain readable so existing suites and saved replays keep working.
    """
    manifest = directory / CASE_MANIFEST
    annotations = directory / STREAM_ANNOTATIONS
    if manifest.exists() or annotations.exists():
        return manifest, annotations
    return directory / "example.json", directory / "timeline.csv"
