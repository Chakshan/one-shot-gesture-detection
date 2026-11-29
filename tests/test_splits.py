"""The ASL training-data rules: signer split (default) and clip split (shared signs, disjoint clips)."""
import csv
import dataclasses

import pytest
import torch
from conftest import ASL_TRAIN, every_gesture_recording

from gesture.data.recording import VideoInfo, save_recording, save_video_index
from gesture.encoder.eval_sets import logged_sets, standard_sets
from gesture.encoder.evaluate import evaluate_run
from gesture.encoder.presets import PRESETS
from gesture.encoder.sampler import RecordingPool
from gesture.encoder.settings import EncoderSettings
from gesture.encoder.splits import ClipSplit, SignerSplit, split_of
from gesture.encoder.train import TrainSettings, load_checkpoint, train

VAL_POOL, TEST_POOL = PRESETS["asl_val"], PRESETS["asl_test"]
SIGNS = ASL_TRAIN + VAL_POOL[:20] + TEST_POOL[:20]  # a small "asl_all": training signs plus some pool signs


@pytest.fixture
def split_dirs(tmp_path, tiny_dirs):
    """ASL where every signer, as in ASL Citizen, also recorded signs outside their split's pool:
    train signers record training and pool signs, val and test signers record training signs too."""
    asl = tmp_path / "asl_split"
    plan = {  # subject: (split, [gesture groups, one recording each])
        "A_P0": ("train", [ASL_TRAIN, VAL_POOL[:20], TEST_POOL[:20]]),
        "A_P1": ("train", [ASL_TRAIN, VAL_POOL[:20], TEST_POOL[:20]]),
        "A_P2": ("train", [ASL_TRAIN]),
        "A_P3": ("val", [VAL_POOL, ASL_TRAIN]), "A_P4": ("val", [VAL_POOL, ASL_TRAIN]),
        "A_P5": ("test", [TEST_POOL, ASL_TRAIN]), "A_P6": ("test", [TEST_POOL, ASL_TRAIN]),
    }
    videos = []
    for k, (subject, (split, groups)) in enumerate(plan.items()):
        for g, group in enumerate(groups):
            rec = every_gesture_recording(f"{subject}_g{g}", subject, 100 * k + g, group, "A00", (640, 480))
            save_recording(rec, "raw", asl)
            videos.append(VideoInfo(rec.video, subject, split, rec.num_frames))
    save_video_index(videos, asl)
    return {**tiny_dirs, "asl": asl}


def settings(split, gestures=SIGNS):
    return EncoderSettings(train_gestures=gestures, asl_split=split)


def asl_videos(split, dirs, gestures=SIGNS):
    s = settings(split, gestures)
    return {r.video for r in split_of(s).training(RecordingPool(s, data_dirs=dirs))["asl"]}


def test_signer_split_trains_on_training_signers_only(split_dirs):
    assert asl_videos("signers", split_dirs, ASL_TRAIN) == {f"A_P{i}_g{g}" for i, n in ((0, 3), (1, 3), (2, 1)) for g in range(n)}
    s = settings("signers")  # pool signs are evaluation signs: refused
    with pytest.raises(ValueError, match="--asl-split clips"):
        SignerSplit().check(s, logged_sets(s, split_dirs), RecordingPool(s, data_dirs=split_dirs))


def test_clip_split_adds_every_clip_evaluation_does_not_use(split_dirs):
    videos = asl_videos("clips", split_dirs)
    # val and test signers' recordings of training signs join training; their pool recordings stay out
    assert {"A_P3_g1", "A_P4_g1", "A_P5_g1", "A_P6_g1"} <= videos
    assert not {"A_P3_g0", "A_P4_g0", "A_P5_g0", "A_P6_g0"} & videos
    assert len(videos) == 11 and len(asl_videos("signers", split_dirs, ASL_TRAIN)) == 7


def test_clip_split_shares_signs_never_clips(split_dirs):
    s = settings("clips")
    pool = RecordingPool(s, data_dirs=split_dirs)
    sets = standard_sets(split_dirs, test=True)
    ClipSplit().check(s, sets, pool)  # shared signs are fine
    trained = {r.video for r in ClipSplit().training(pool)["asl"]}
    assert not trained & ClipSplit.evaluation_videos(pool, sets)
    assert set(SIGNS) & set(VAL_POOL)  # the run does train on validation signs


def test_settings_reject_an_unknown_split():
    with pytest.raises(ValueError, match="asl_split"):
        EncoderSettings(asl_split="people")
    assert EncoderSettings().asl_split == "signers"


def test_command_line_flag():
    from gesture.encoder.train import build_parser
    assert build_parser().parse_args(["run"]).asl_split == "signers"
    args = build_parser().parse_args(["run", "--asl-split", "clips", "--gestures", "asl_all"])
    assert (args.asl_split, args.gestures) == ("clips", "asl_all")
    with pytest.raises(SystemExit):
        build_parser().parse_args(["run", "--asl-split", "people"])
    assert "A00" not in PRESETS["asl_all"] and set(VAL_POOL) <= set(PRESETS["asl_all"])


def test_train_and_evaluate_with_clip_split(tmp_path, split_dirs):
    s = dataclasses.replace(settings("clips"), background_windows=2)
    ts = TrainSettings(steps=2, episodes_per_step=2, validate_every=2, validation_episodes=3)
    run = tmp_path / "run"
    train(s, ts, run, data_dirs=split_dirs, device=torch.device("cpu"))
    assert load_checkpoint(run / "step_00002.pt")[1].asl_split == "clips"
    out = evaluate_run(run, data_dirs=split_dirs, cache_dir=tmp_path / "cache", device=torch.device("cpu"),
                       episodes=3, test=True)
    sets = {r["set"] for r in csv.DictReader(open(out / "predictions.csv"))}
    assert {"val/asl/20way", "test/asl/5way", "transfer/ipn/5way", "transfer/zenodo/5way"} <= sets
