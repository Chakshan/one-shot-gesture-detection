"""The dual shape/dynamics encoder: invariances, temporal signal and train/checkpoint plumbing."""
import csv
import dataclasses

import pytest
import torch

from conftest import ASL_ONLY
from gesture.encoder.evaluate import evaluate_run
from gesture.encoder.models import architecture_of, build_model, settings_type
from gesture.encoder.models.dual_shape import DualShapeEncoder, DualShapeSettings, shape_dynamics
from gesture.encoder.settings import EncoderSettings
from gesture.encoder.train import TrainSettings, build_parser, load_checkpoint, model_settings, train

SMALL = DualShapeSettings(width=16, dynamic_width=8, embedding_dim=12, dynamic_embedding_dim=4)


def inputs():
    g = torch.Generator().manual_seed(12)
    return torch.randn(3, 32, 44, generator=g), torch.rand(3, 32, generator=g) > 0.2


def test_unit_vectors_and_exact_distance_fusion():
    x, mask = inputs()
    model = DualShapeEncoder(SMALL).eval()
    shape, dynamic = model.encode_branches(x, mask)
    fused = model(x, mask)
    assert fused.shape == (3, SMALL.embedding_dim)
    torch.testing.assert_close(fused.norm(dim=-1), torch.ones(3))
    expected = ((1 - SMALL.dynamic_weight) * torch.cdist(shape, shape).square()
                + SMALL.dynamic_weight * torch.cdist(dynamic, dynamic).square())
    torch.testing.assert_close(torch.cdist(fused, fused).square(), expected, atol=1e-6, rtol=1e-5)


def test_wrist_motion_scale_presence_column_and_masked_garbage_are_ignored():
    x, mask = inputs()
    changed = x.clone()
    changed[..., 40:] = torch.randn_like(changed[..., 40:]) * 100
    changed[~mask] = float('nan')
    model = DualShapeEncoder(SMALL).eval()
    torch.testing.assert_close(model(x, mask), model(changed, mask))


@pytest.mark.parametrize('kernel', [1, 3, 5])
def test_static_shape_has_zero_dynamics_even_at_boundaries_and_gaps(kernel):
    x, mask = inputs()
    shape = x[:, :1, :40].expand(-1, 32, -1).clone()
    shape[~mask] = float('nan')
    dynamics = shape_dynamics(shape, mask, kernel)
    torch.testing.assert_close(dynamics, torch.zeros_like(dynamics), atol=1e-6, rtol=0)


def test_dynamics_excludes_constant_pose_offset_and_sees_temporal_order():
    x, mask = inputs()
    shape = x[..., :40]
    offset = torch.randn(3, 1, 40)
    a = shape_dynamics(shape, mask)
    b = shape_dynamics(shape + offset, mask)
    torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
    mask[:] = True
    assert not torch.allclose(shape_dynamics(shape, mask), shape_dynamics(shape.flip(1), mask))
    # Both views still train: source one-shot losses must be able to update either branch.
    model = DualShapeEncoder(SMALL)
    z = model(x, mask)
    torch.cdist(z[:1], z[1:]).sum().backward()
    for branch in (model.shape_branch, model.dynamic_branch):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in branch.parameters())


def test_delta_never_spans_a_missing_frame_and_empty_windows_stay_finite():
    shape = torch.zeros(1, 4, 40)
    shape[:, 2:] = 10
    mask = torch.tensor([[True, False, True, True]])
    d = shape_dynamics(shape, mask, smoothing_kernel=1)
    torch.testing.assert_close(d[..., 40:], torch.zeros(1, 4, 40))
    x = torch.full((1, 32, 44), float('nan'))
    z = DualShapeEncoder(SMALL)(x, torch.zeros(1, 32, dtype=torch.bool))
    assert torch.isfinite(z).all()
    torch.testing.assert_close(z.norm(dim=-1), torch.ones(1))


def test_registry_cli_and_rejected_incompatible_settings():
    args = build_parser().parse_args(['pilot', '--model', 'dual_shape', '--dynamic-width', '32'])
    settings = model_settings(args)
    assert settings.dynamic_width == 32 and settings.pooling == 'segments'
    assert architecture_of(settings).name == 'dual_shape'
    assert settings_type('DualShapeSettings') is DualShapeSettings
    assert isinstance(build_model(settings), DualShapeEncoder)
    with pytest.raises(ValueError, match='dynamic_weight'):
        DualShapeSettings(dynamic_weight=0)
    with pytest.raises(ValueError, match='smoothing_kernel'):
        DualShapeSettings(smoothing_kernel=2)
    with pytest.raises(ValueError, match='position'):
        EncoderSettings(model=SMALL, position=True).featurizer


def test_train_reload_and_standard_evaluation(tmp_path, tiny_dirs):
    settings = dataclasses.replace(ASL_ONLY, model=SMALL)
    ts = TrainSettings(steps=2, episodes_per_step=2, validate_every=2, validation_episodes=3,
                       background_weight=0)
    run = tmp_path / 'run'
    model = train(settings, ts, run, data_dirs=tiny_dirs, device=torch.device('cpu'))
    restored, saved = load_checkpoint(run / 'step_00002.pt')
    assert saved == settings
    x, mask = inputs()
    torch.testing.assert_close(model(x, mask), restored(x, mask))
    out = evaluate_run(run, step=2, data_dirs=tiny_dirs, cache_dir=tmp_path / 'cache',
                       device=torch.device('cpu'), episodes=3)
    with (out / 'predictions.csv').open() as f:
        methods = {r['method'] for r in csv.DictReader(f)}
    assert {'encoder', 'raw', 'dtw', 'untrained_0'} <= methods


@pytest.mark.parametrize('extra, error', [
    ({'drift_episodes': 0., 'drift_signs': 2, 'drift_travel': [.8, 1.6]}, None),
    ({'preprocessing': 'legacy', 'motion_preprocessing': False, 'motion_weights': [1., 0., 0.]}, None),
    ({'preprocessing': 'tracked_mirror_nearest_v1'}, 'experimental preprocessing'),
    ({'motion_preprocessing': True}, 'experimental preprocessing'),
    ({'drift_episodes': .5}, 'drift augmentation'),
])
def test_historical_checkpoint_settings(tmp_path, extra, error):
    settings = dataclasses.replace(ASL_ONLY, model=SMALL)
    model = DualShapeEncoder(SMALL).eval()
    path = tmp_path / 'historical.pt'
    torch.save({'settings': dataclasses.asdict(settings) | extra,
                'model_type': 'DualShapeSettings', 'model': model.state_dict()}, path)
    if error:
        with pytest.raises(ValueError, match=error):
            load_checkpoint(path)
    else:
        restored, saved = load_checkpoint(path)
        assert saved == settings
        x, mask = inputs()
        torch.testing.assert_close(restored(x, mask), model(x, mask))
