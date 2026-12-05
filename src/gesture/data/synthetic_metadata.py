"""Metadata filenames shared by synthetic generation, evaluation and previews."""

from pathlib import Path

CASE_MANIFEST = "case_manifest.json"
STREAM_ANNOTATIONS = "stream_annotations.csv"


def case_metadata_paths(directory: Path) -> tuple[Path, Path]:
    """Return the canonical manifest and annotation paths for a case."""
    return directory / CASE_MANIFEST, directory / STREAM_ANNOTATIONS
