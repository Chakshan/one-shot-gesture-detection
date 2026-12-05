"""Source audits preserve difficult evaluation data and fail closed on invalid splits/data."""

import dataclasses
import json

import numpy as np
import pytest

from gesture.config import FPS
from gesture.data.audit import audit, index_assignments, nog_windows, write_audit
from gesture.data.recording import Recording, VideoInfo, list_videos, save_recording, save_video_index
from gesture.encoder.presets import PRESETS
from gesture.evaluation import EvalSettings


def recording(video, subject, labels, bounds, present):
    lm = np.random.default_rng(0).uniform(.2, .8, (len(present), 21, 3)).astype(np.float32)
    lm[~present] = np.nan
    return Recording(video, subject, lm, present, np.array(bounds, np.int32), np.array(labels), (640, 480))


@pytest.fixture
def sources(tmp_path):
    dirs = {d: tmp_path / d for d in ("asl", "ipn")}
    pools = {s: list(PRESETS[f"asl_{s}"][:12]) for s in ("train", "val", "test")}
    videos = []
    for split in pools:
        for person in range(2):
            subject = f"A_{split}{person}"
            for i, code in enumerate(pools[split]):
                present = np.ones(90, bool)
                present[:15] = present[75:] = False
                if split == "val" and person == 0 and i == 0:
                    present[15:75] = np.arange(60) % 3 == 0  # Retained, but fails both quality rules.
                rec = recording(f"{subject}_{i}", subject, ["A00", code, "A00"],
                                [(0, 15), (15, 75), (75, 90)], present)
                save_recording(rec, "raw", dirs["asl"])
                videos.append(VideoInfo(rec.video, rec.subject, split, rec.num_frames))
    # A training signer's recording of a held-out sign may exist on disk, but is NOT assigned.
    rec = recording("A_outside", "A_train0", [pools["val"][0]], [(0, 60)], np.ones(60, bool))
    save_recording(rec, "raw", dirs["asl"])
    videos.append(VideoInfo(rec.video, rec.subject, "train", rec.num_frames))
    save_video_index(videos, dirs["asl"])
    videos = []
    for person in range(4):
        split = "train" if person < 3 else "test"
        rec = recording(f"I{person}_v", f"I{person}", ["NOG", "C1F", "NOG"],
                        [(0, 100), (100, 130), (130, 230)], np.ones(230, bool))
        save_recording(rec, "raw", dirs["ipn"])
        videos.append(VideoInfo(rec.video, rec.subject, split, rec.num_frames))
    save_video_index(videos, dirs["ipn"])
    return dirs, pools


def run_audit(sources, **kwargs):
    dirs, pools = sources
    return audit(dirs, validation_subjects=1, pools=pools, **kwargs)


def test_manifest_assignments_determinism_and_frozen_outputs(sources, tmp_path):
    result = run_audit(sources)
    assert result.report["ready"], result.report["errors"]
    ipn = result.manifest["ipn"]
    assert {s: len(v) for s, v in ipn["subjects"].items()} == {"train": 2, "val": 1, "test": 1}
    assert ipn["subjects"]["test"] == ["I3"]
    assert "A_outside" not in result.manifest["asl"]["recordings"]["train"]
    assert next(r for r in result.recordings if r["video"] == "A_outside")["role"] == "outside_sign_pool"
    assert ipn["nog_segments"]["I0_v"] == [[0, 100], [130, 230]]
    assert all(r["sha256"] and r["status"] == "ok" for r in result.recordings)
    out = tmp_path / "audit"
    write_audit(result, out)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    write_audit(run_audit(sources), out)
    assert before == {p.name: p.read_bytes() for p in out.iterdir()}
    videos = list_videos(sources[0]["ipn"])
    assert index_assignments(videos, "ipn", 0, 1) == index_assignments(videos[::-1], "ipn", 0, 1)


def test_low_tracking_stream_instance_is_retained_and_counted(sources):
    result = run_audit(sources)
    poor = next(r for r in result.segments if r["video"] == "A_val0_0")
    assert not poor["support_eligible"] and not poor["training_query_eligible"]
    assert "A_val0_0" in result.manifest["asl"]["recordings"]["val"]
    sign = result.report["datasets"]["asl"]["val"]["coverage"]["per_sign"][poor["label"]]
    assert sign["stream_instances_retained"] == 2
    assert sign["eligible_demonstrations"] == 1
    assert sign["ordered_cross_person_demo_stream_pairs"] == 1
    assert sign["ordered_cross_person_demo_training_query_pairs"] == 0
    pairs = result.report["datasets"]["asl"]["val"]["coverage"]["cross_person_signer_pairs"]
    assert poor["label"] in next(p for p in pairs if p["stream_subject"] == poor["subject"])["signs"]


@pytest.mark.parametrize("problem", ["missing", "corrupt", "wrong_subject", "wrong_length", "infinite"])
def test_invalid_sources_produce_diagnostics_without_a_manifest(sources, tmp_path, problem):
    dirs, _ = sources
    path = dirs["asl"] / "processed/raw/A_val0_0.npz"
    if problem == "missing":
        path.unlink()
    elif problem == "corrupt":
        path.write_bytes(b"invalid archive")
    else:
        with np.load(path) as f:
            arrays = {k: f[k] for k in f.files}
        if problem == "wrong_subject":
            arrays["subject"] = "somebody_else"
        elif problem == "wrong_length":
            arrays["landmarks"] = arrays["landmarks"][:-1]
            arrays["present"] = arrays["present"][:-1]
        else:
            arrays["landmarks"][15, 0, 0] = np.inf
        np.savez_compressed(path, **arrays)
    result = run_audit(sources)
    assert not result.report["integrity_passed"] and not result.report["ready"]
    assert result.manifest is None
    assert any(e.get("video") == "A_val0_0" for e in result.report["errors"])
    out = tmp_path / "failed_audit"
    write_audit(result, out)
    assert (out / "audit.json").exists() and not (out / "splits.json").exists()


def test_subject_overlap_duplicate_index_and_family_leakage_are_rejected(sources):
    dirs, pools = sources
    videos = list_videos(dirs["ipn"])
    with pytest.raises(ValueError, match="duplicate recording"):
        index_assignments(videos + [videos[0]], "ipn", 0, 1)
    with pytest.raises(ValueError, match="subjects.*overlap"):
        index_assignments(videos + [dataclasses.replace(videos[0], video="other", split="test")], "ipn", 0, 1)
    bad_pools = {**pools, "train": ["A_CARROT1"], "val": ["A_CARROT2"]}
    with pytest.raises(ValueError, match="sign family overlap"):
        audit(dirs, validation_subjects=1, pools=bad_pools)


def test_changed_data_cannot_overwrite_frozen_artifacts(sources, tmp_path):
    out = tmp_path / "frozen"
    write_audit(run_audit(sources), out)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    path = sources[0]["asl"] / "processed/raw/A_val0_1.npz"
    with np.load(path) as f:
        arrays = {k: f[k] for k in f.files}
    arrays["landmarks"][20, 0, 0] += .01
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match="frozen audit differs"):
        write_audit(run_audit(sources), out)
    assert before == {p.name: p.read_bytes() for p in out.iterdir()}


def test_nog_window_counts_match_brute_force_and_distinguish_history():
    present = np.ones(150, bool)
    present[30:50] = False
    rec = recording("I", "I", ["C1F", "NOG"], [(0, 30), (30, 150)], present)
    counts = nog_windows(rec, 30, 150, EvalSettings())
    for seconds, actual in counts.items():
        span = round(float(seconds) * FPS)
        ends = list(range(30 + span, 151))
        valid = [e for e in ends if present[max(0, e-30):e].sum() / 30 >= .5]
        assert actual == {"candidate_ends": len(ends), "training_rule_eligible_ends": len(valid),
                          "self_contained_eligible_ends": sum(e-30 >= 30 for e in valid)}
    assert counts["0.5"]["training_rule_eligible_ends"] > counts["0.5"]["self_contained_eligible_ends"]


def test_inadequate_vocabulary_is_reported_not_silently_reduced(sources):
    dirs, pools = sources
    pools = {s: c[:5] for s, c in pools.items()}
    result = audit(dirs, pools=pools, validation_subjects=1)
    assert result.report["integrity_passed"] and not result.report["benchmark_feasible"]
    assert not result.report["ready"]
    coverage = result.report["datasets"]["asl"]["val"]["coverage"]
    assert coverage["vocabulary_feasibility"]["10"]["signer_pairs_with_target_vocabulary"] == 0
    assert coverage["vocabulary_feasibility"]["5"]["signer_pairs_with_target_vocabulary_and_distractors"] == 0


def test_legacy_checkpoint_exposure_is_explicit(sources, tmp_path):
    settings = {"settings": {"train_gestures": sources[1]["train"]}, "model_type": "ConvSettings",
                "train_settings": {"background_weight": .3, "seed": 0}}
    runs = tmp_path / "runs"
    for name, weight in (("asl_bg0.3_s0", .3), ("asl_s0", 0.)):
        p = runs / name
        p.mkdir(parents=True)
        settings["train_settings"]["background_weight"] = weight
        (p / "settings.json").write_text(json.dumps(settings))
    result = run_audit(sources, runs_dir=runs)
    baseline, background = result.report["existing_checkpoint_exposure"]
    assert baseline["background_validation_subject_overlap"] == []
    assert len(background["background_validation_subject_overlap"]) == 1
    assert "inferred" in background["background_exposure_evidence"]
