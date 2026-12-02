"""Paired synthetic examples must preserve source data and prevent leakage and hidden changes."""

import copy
import dataclasses

import numpy as np
import pytest

from test_audit import sources  # Shared, realistic one-sign-per-recording fixture.
from gesture.data.audit import audit, write_audit
from gesture.data.recording import (Recording, load_recording, list_videos, save_recording,
                                    save_video_index)
from gesture.data.synthetic import (ExampleSettings, Sources, assemble, build, source_part,
                                    verify, write_example)


@pytest.fixture
def frozen_example(sources, tmp_path):
    dirs, pools = sources
    # The only available stream signer has poor tracking on EVERY sign. They must remain
    # eligible as stream performances, even though none can serve as demonstrations.
    for v in list_videos(dirs["asl"]):
        if v.subject == "A_val0":
            rec = load_recording(v.video, "raw", dirs["asl"])
            present = rec.present.copy()
            present[15:75] = np.arange(60) % 3 == 0
            lm = rec.landmarks.copy()
            lm[~present] = np.nan
            save_recording(dataclasses.replace(rec, landmarks=lm, present=present), "raw", dirs["asl"])
    # Enough distinct NOG source frames to fill a minute without recycling an interval.
    ipn_videos = []
    for v in list_videos(dirs["ipn"]):
        original = load_recording(v.video, "raw", dirs["ipn"])
        present = np.ones(6000, bool)
        present[::13] = False
        lm = np.tile(original.landmarks[0:1], (6000, 1, 1))
        lm[~present] = np.nan
        rec = Recording(v.video, v.subject, lm, present, np.array([[0,3000],[3000,3030],[3030,6000]], np.int32),
                        np.array(["NOG", "C1F", "NOG"]), original.image_size)
        save_recording(rec, "raw", dirs["ipn"])
        ipn_videos.append(dataclasses.replace(v, num_frames=rec.num_frames))
    save_video_index(ipn_videos, dirs["ipn"])
    protocol = tmp_path / "protocol"
    result = audit(dirs, validation_subjects=1, pools=pools)
    assert result.report["ready"]
    write_audit(result, protocol)
    return protocol, dirs


def test_exact_pairing_provenance_and_difficult_streams_retained(frozen_example):
    protocol, dirs = frozen_example
    src = Sources(protocol, dirs)
    streams, timelines, manifest = build(src, ExampleSettings())
    assert manifest["demo_subject"] == "A_val1"
    assert manifest["stream_asl_subject"] == "A_val0"
    assert len(manifest["vocabulary"]) == 5
    targets = [r for r in timelines["control"] if r["activity"] == "target"]
    assert len(targets) == 5 and targets[2]["start"] - targets[1]["end"] == 9
    for r in targets:
        assert streams["control"].present[r["start"]:r["end"]].mean() < .7
    assert streams["control"].num_frames == streams["mixed"].num_frames == 1800
    outside = np.ones(1800, bool)
    for r in manifest["replacement_slots"]:
        outside[r["start"]:r["end"]] = False
    np.testing.assert_equal(streams["control"].landmarks[outside], streams["mixed"].landmarks[outside])
    np.testing.assert_array_equal(streams["control"].present[outside], streams["mixed"].present[outside])
    verify(src, streams, timelines, manifest)
    assert all(p["subject"] in src.manifest[p["dataset"]]["subjects"]["val"]
               for parts in manifest["streams"].values() for p in parts)


def test_saved_outputs_reload_and_generation_is_deterministic(frozen_example, tmp_path):
    protocol, dirs = frozen_example
    first, second = tmp_path / "example1", tmp_path / "example2"
    m1 = write_example(Sources(protocol, dirs), ExampleSettings(), first)
    m2 = write_example(Sources(protocol, dirs), ExampleSettings(), second)
    assert m1 == m2
    files = {p.relative_to(first): p.read_bytes() for p in first.rglob("*") if p.is_file()}
    assert files == {p.relative_to(second): p.read_bytes() for p in second.rglob("*") if p.is_file()}
    for name in ("control", "mixed"):
        assert load_recording(name, "raw", first).num_frames == 1800
    assert b"No hand detected" in files[next(p for p in files if p.name == "preview.html")]
    with pytest.raises(FileExistsError):
        write_example(Sources(protocol, dirs), ExampleSettings(seed=2), first)


def test_changed_source_is_rejected_before_outputs(frozen_example, tmp_path):
    protocol, dirs = frozen_example
    src = Sources(protocol, dirs)
    video = src.manifest["asl"]["recordings"]["val"][0]
    rec = load_recording(video, "raw", dirs["asl"])
    lm = rec.landmarks.copy()
    lm[rec.present, 0, 0] += .01
    save_recording(dataclasses.replace(rec, landmarks=lm), "raw", dirs["asl"])
    out = tmp_path / "must_not_exist"
    with pytest.raises(ValueError, match="source hash differs"):
        write_example(src, ExampleSettings(), out)
    assert not out.exists()


def test_rejects_training_or_test_source_and_unauthorized_nog(frozen_example):
    protocol, dirs = frozen_example
    src = Sources(protocol, dirs)
    for split in ("train", "test"):
        video = src.manifest["asl"]["recordings"][split][0]
        with pytest.raises(ValueError, match="not assigned to validation"):
            src.get("asl", video)
    video = src.manifest["ipn"]["recordings"]["val"][0]
    with pytest.raises(ValueError, match="outside an authorized NOG"):
        source_part(src, "ipn", video, 2990, 3040, "nog")


def test_changed_inventory_and_index_are_rejected(frozen_example):
    protocol, dirs = frozen_example
    p = protocol / "recordings.csv"
    content = p.read_text()
    p.write_text(content.replace("A_val0_0", "A_changed", 1))
    with pytest.raises(ValueError, match="inventory differs"):
        Sources(protocol, dirs)
    p.write_text(content)
    index = dirs["asl"] / "processed/videos.csv"
    index.write_text(index.read_text() + "\n")
    with pytest.raises(ValueError, match="index differs"):
        Sources(protocol, dirs)


def test_verification_catches_corrupt_target_annotation_and_mapping(frozen_example):
    protocol, dirs = frozen_example
    src = Sources(protocol, dirs)
    streams, timelines, manifest = build(src, ExampleSettings())
    bad = copy.deepcopy(timelines)
    target = next(r for r in bad["mixed"] if r["activity"] == "target")
    target["start"] += 1
    with pytest.raises(ValueError, match="annotations disagree with source"):
        verify(src, streams, bad, manifest)
    bad = copy.deepcopy(manifest)
    bad["streams"]["control"][0]["source_sha256"] = "wrong"
    with pytest.raises(ValueError, match="invalid offsets, identity or hash"):
        verify(src, streams, timelines, bad)


def test_verification_checks_replacement_slots_and_isolation(frozen_example):
    protocol,dirs=frozen_example
    src=Sources(protocol,dirs)
    streams,timelines,manifest=build(src,ExampleSettings(replacement_margin_s=5))
    bad=copy.deepcopy(manifest)
    bad["replacement_slots"][0]["start"]-=1
    with pytest.raises(ValueError,match="replacement slot differs"):
        verify(src,streams,timelines,bad)
    bad=copy.deepcopy(manifest)
    bad["settings"]["replacement_margin_s"]=100
    with pytest.raises(ValueError,match="isolation margin"):
        verify(src,streams,timelines,bad)


def test_too_short_stream_fails_without_writing_partial_outputs(frozen_example, tmp_path):
    protocol, dirs = frozen_example
    out = tmp_path / "too_short"
    with pytest.raises(ValueError, match="too short"):
        write_example(Sources(protocol, dirs), ExampleSettings(seconds=5), out)
    assert not out.exists()


@pytest.mark.parametrize("settings", [{"seconds": float("nan")}, {"adjacent_gap_s": .1},
                                    {"replacement_margin_s": 2}, {"min_nog_presence": .2}])
def test_invalid_generation_settings_rejected(settings):
    with pytest.raises(ValueError):
        ExampleSettings(**settings)


def test_mixed_image_sizes_cannot_silently_distort_geometry(frozen_example):
    protocol, dirs = frozen_example
    src = Sources(protocol, dirs)
    asl = src.manifest["asl"]["recordings"]["val"][0]
    ipn = src.manifest["ipn"]["recordings"]["val"][0]
    rec = src.get("ipn", ipn)
    src.cache["ipn", ipn] = dataclasses.replace(rec, image_size=(320, 240))
    parts = [source_part(src, "asl", asl, 0, 90, "target"), source_part(src, "ipn", ipn, 0, 90, "nog")]
    with pytest.raises(ValueError, match="source image sizes differ"):
        assemble(src, parts, "bad", "A_val0")
