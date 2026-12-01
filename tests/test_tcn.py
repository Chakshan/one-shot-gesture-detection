"""The causal TCN encoder, its streaming inputs, and the --model plumbing around them."""
import argparse
import csv
import dataclasses

import numpy as np
import pytest
import torch
from conftest import ASL_ONLY

from gesture.data.features import FPS, MAX_SPEED, MOVEMENT, NUM_FEATURES, frame_windows, windows
from gesture.encoder import evaluate
from gesture.encoder.evaluate import evaluate_run, reference_settings
from gesture.encoder.inputs import FrameWindows, ResampledWindows
from gesture.encoder.models import ARCHITECTURES, architecture_of, build_model, settings_type
from gesture.encoder.models.blocks import TemporalBlock
from gesture.encoder.models.conv import ConvSettings
from gesture.encoder.models.tcn import TCNEncoder, TCNSettings
from gesture.encoder.sampler import EpisodeSampler, RecordingPool
from gesture.encoder.settings import augmentation
from gesture.encoder.train import TrainSettings, add_model_arguments, load_checkpoint, model_settings, train
from test_features import hand_px, recording

SMALL = TCNSettings(width=16, embedding_dim=8, dilations=(1, 2, 4))  # receptive field 15


def tcn(settings=SMALL, features=NUM_FEATURES):
    torch.manual_seed(0)
    return TCNEncoder(settings, features).eval()


def stream(frames, batch=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    mask = torch.rand(batch, frames, generator=g) > 0.2
    return torch.randn(batch, frames, NUM_FEATURES, generator=g) * mask.unsqueeze(-1), mask


# --- model ---------------------------------------------------------------------------------------

def test_receptive_field():
    assert TCNSettings().receptive_field == 127 and SMALL.receptive_field == 15
    assert TCNSettings(kernel_size=2, dilations=(1, 1)).receptive_field == 3


def test_causal_block_never_reads_the_future():
    torch.manual_seed(0)
    block = TemporalBlock(8, 3, dilation=2, dropout=0.0, causal=True).eval()
    x = torch.randn(1, 20, 8)
    y = x.clone()
    y[:, 12:] += 5.0  # change the future
    torch.testing.assert_close(block(x)[:, :12], block(y)[:, :12])
    assert not torch.allclose(block(x)[:, 12:], block(y)[:, 12:])


def test_shape_unit_length_and_last_hand_frame():
    model = tcn()
    x, mask = stream(30)
    out = model(x, mask)
    assert out.shape == (2, 8)
    torch.testing.assert_close(out.norm(dim=-1), torch.ones(2))
    mask[:, -3:] = False  # the last frames lose their hand: the embedding is the last frame that has one
    x = x * mask.unsqueeze(-1)
    last = int(mask[0].nonzero().max())
    torch.testing.assert_close(model(x, mask)[0], model.embed_frames(x, mask)[0, last])


def test_window_embedding_equals_the_streaming_embedding():
    """Training on receptive-field windows trains the streaming model: frame t of a long stream gets
    exactly the embedding of the window ending at t."""
    model = tcn()
    rf = SMALL.receptive_field
    x, mask = stream(60)
    mask[:, :] = True
    frames = model.embed_frames(x, mask)
    for t in (rf - 1, 30, 59):
        window = slice(t - rf + 1, t + 1)
        torch.testing.assert_close(model(x[:, window], mask[:, window]), frames[:, t], atol=1e-5, rtol=1e-5)


def test_frames_beyond_the_receptive_field_do_not_matter():
    model = tcn()
    x, mask = stream(40)
    y = x.clone()
    y[:, : 40 - SMALL.receptive_field] = torch.randn_like(y[:, : 40 - SMALL.receptive_field])
    torch.testing.assert_close(model(x, mask), model(y, mask))


# --- streaming features ---------------------------------------------------------------------------

def test_frame_windows_velocity_and_layout():
    frames = [hand_px(offset=(200 + 4 * t, 240)) for t in range(40)]  # wrist moves +4 px per frame in x
    present = np.ones(40, bool)
    present[20] = False
    rec = recording(frames, present=present)
    feats, mask = frame_windows(rec, np.array([40]), 30)
    assert feats.shape == (1, 30, NUM_FEATURES) and mask.shape == (1, 30)
    size = 95.0  # wrist to middle knuckle in hand_px, the longest palm segment
    t = np.flatnonzero(mask[0])
    expected = 4 / size * FPS
    hand_after_gap = 21 - 10  # window frame of video frame 21, whose previous frame has no hand
    good = [i for i in t if i != hand_after_gap]
    np.testing.assert_allclose(feats[0, good, MOVEMENT.start], expected, rtol=1e-4)
    np.testing.assert_allclose(feats[0, good, MOVEMENT.start + 1], 0.0, atol=1e-5)
    np.testing.assert_array_equal(feats[0, hand_after_gap, MOVEMENT], 0.0)  # no previous hand, no velocity
    np.testing.assert_array_equal(feats[0, ~mask[0]], 0.0)
    assert np.abs(feats[..., MOVEMENT]).max() <= MAX_SPEED


def test_frame_windows_shape_columns_match_resampled_windows():
    frames = [hand_px(scale=1 + 0.01 * t, offset=(300, 200 + t)) for t in range(32)]
    rec = recording(frames)
    native, _ = frame_windows(rec, np.array([32]), 32)
    resampled, _ = windows(rec, np.array([32]), seconds=32 / FPS)  # 32 frames over 32 frames: identity
    np.testing.assert_allclose(native[..., :40], resampled[..., :40], atol=1e-6)
    np.testing.assert_array_equal(native[..., 43], resampled[..., 43])


def test_frame_windows_before_the_video_count_as_no_hand():
    rec = recording([hand_px() for _ in range(10)])
    feats, mask = frame_windows(rec, np.array([5]), 20)
    assert not mask[0, :15].any() and mask[0, 15:].all()
    np.testing.assert_array_equal(feats[0, :15], 0.0)


# --- featurizers and settings ----------------------------------------------------------------------

def test_each_architecture_declares_its_input():
    assert ConvSettings().featurizer(position=True) == ResampledWindows(position=True)
    assert TCNSettings().featurizer() == FrameWindows(127)
    s = dataclasses.replace(ASL_ONLY, model=SMALL, position=True)
    assert s.featurizer == FrameWindows(15, position=True) and s.num_features == NUM_FEATURES + 2
    assert ASL_ONLY.featurizer == ResampledWindows() and ASL_ONLY.num_features == NUM_FEATURES


def test_span_augmentation_needs_resampled_windows():
    dataclasses.replace(ASL_ONLY, **augmentation("speed"))  # fine for conv
    with pytest.raises(ValueError, match="span"):
        dataclasses.replace(ASL_ONLY, model=SMALL, **augmentation("speed"))
    dataclasses.replace(ASL_ONLY, model=SMALL, **augmentation("noise,rotation,scale"))  # the others are fine


def test_registry():
    assert set(ARCHITECTURES) == {"conv", "tcn", "dual_shape"}
    assert architecture_of(SMALL).name == "tcn" and architecture_of(ConvSettings()).name == "conv"
    assert settings_type("TCNSettings") is TCNSettings and settings_type("ConvSettings") is ConvSettings
    assert isinstance(build_model(SMALL, 46), TCNEncoder)
    with pytest.raises(ValueError, match="unknown model_type"):
        settings_type("LSTMSettings")


def parse(*argv):
    parser = argparse.ArgumentParser()
    add_model_arguments(parser)
    return parser.parse_args(argv)


def test_command_line_model_settings():
    assert model_settings(parse()) == ConvSettings()  # default: the existing conv encoder
    assert model_settings(parse("--pooling", "segments", "--width", "64")) == ConvSettings(width=64, pooling="segments")
    assert model_settings(parse("--model", "tcn")) == TCNSettings()
    assert model_settings(parse("--model", "tcn", "--dilations", "1", "2", "--dropout", "0.2")) == \
        TCNSettings(dilations=(1, 2), dropout=0.2)
    with pytest.raises(ValueError, match="--pooling applies to --model conv"):
        model_settings(parse("--model", "tcn", "--pooling", "segments"))
    with pytest.raises(ValueError, match="--dilations applies to --model tcn"):
        model_settings(parse("--dilations", "1", "2"))


# --- sampler, training, evaluation --------------------------------------------------------------------

def test_episodes_use_the_architecture_windows(tiny_dirs):
    conv = dataclasses.replace(ASL_ONLY, background_windows=0)  # tiny ASL data has no background footage
    settings = dataclasses.replace(conv, model=SMALL)
    recs = RecordingPool(settings, data_dirs=tiny_dirs).split("asl", "train")
    tcn_ep = EpisodeSampler(recs, settings, np.random.default_rng(0)).sample()
    conv_ep = EpisodeSampler(recs, conv, np.random.default_rng(0)).sample()
    assert tcn_ep.support.shape == (5, 15, NUM_FEATURES) and conv_ep.support.shape == (5, 32, NUM_FEATURES)
    assert tcn_ep.support_sources == conv_ep.support_sources  # same instances, different windows
    aug = dataclasses.replace(settings, **augmentation("noise,rotation,scale"))
    assert EpisodeSampler(recs, aug, np.random.default_rng(0)).sample().support.shape == (5, 15, NUM_FEATURES)


def test_train_reload_and_evaluate_tcn(tmp_path, tiny_dirs):
    settings = dataclasses.replace(ASL_ONLY, model=SMALL)
    ts = TrainSettings(steps=2, episodes_per_step=2, validate_every=2, validation_episodes=3)
    run = tmp_path / "run"
    model = train(settings, ts, run, data_dirs=tiny_dirs, device=torch.device("cpu"))
    reloaded, reloaded_settings = load_checkpoint(run / "step_00002.pt")
    assert reloaded_settings == settings and isinstance(reloaded, TCNEncoder)
    x, mask = stream(15)
    torch.testing.assert_close(reloaded(x, mask), model(x, mask))

    out = evaluate_run(run, data_dirs=tiny_dirs, cache_dir=tmp_path / "cache", device=torch.device("cpu"), episodes=3)
    methods = {r["method"] for r in csv.DictReader(open(out / "predictions.csv"))}
    assert {"encoder", "raw", "dtw", "untrained_0"} <= methods
    assert reference_settings(settings).featurizer == ResampledWindows()


def test_baselines_are_shared_between_architectures(tmp_path, tiny_dirs, monkeypatch):
    """raw and DTW come from the reference windows, so a TCN run reuses a conv run's cached baselines."""
    ts = TrainSettings(steps=1, episodes_per_step=2, validate_every=1, validation_episodes=3)
    kwargs = dict(data_dirs=tiny_dirs, cache_dir=tmp_path / "cache", device=torch.device("cpu"), episodes=3)
    train(ASL_ONLY, ts, tmp_path / "conv", data_dirs=tiny_dirs, device=torch.device("cpu"))
    evaluate_run(tmp_path / "conv", **kwargs)
    train(dataclasses.replace(ASL_ONLY, model=SMALL), ts, tmp_path / "tcn", data_dirs=tiny_dirs, device=torch.device("cpu"))
    monkeypatch.setattr(evaluate, "dtw_distances", lambda episodes: pytest.fail("DTW recomputed for the TCN run"))
    evaluate_run(tmp_path / "tcn", **kwargs)
