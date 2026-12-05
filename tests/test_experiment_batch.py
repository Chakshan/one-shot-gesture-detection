"""Frozen batch settings and guards protect background work from live edits."""
import dataclasses
import json
from pathlib import Path

import pytest

from gesture.data.audit import digest
from gesture.encoder.models.conv import ConvSettings
from gesture.encoder.models.dual_shape import DualShapeSettings
from gesture.encoder.presets import PRESETS
from gesture.experiment_batch import guard,prepare,settings_for


def test_batch_reconstructs_both_architectures_from_declared_settings(tmp_path):
    folder=tmp_path/'sources';folder.mkdir()
    signs=list(PRESETS['asl_train'][:8])
    (folder/'splits.json').write_text(json.dumps({'asl':{'gestures':{'train':signs}}}))
    plan={'source_splits':str(folder),'spec':{'encoder_settings':{'background_windows':10,'max_window_s':3.,'asl_split':'signers'},
          'architectures':{'conv':{'model_type':'ConvSettings','model':dataclasses.asdict(ConvSettings(pooling='segments'))},
                           'dual_shape':{'model_type':'DualShapeSettings','model':dataclasses.asdict(DualShapeSettings())}}}}
    for name,kind in [('conv',ConvSettings),('dual_shape',DualShapeSettings)]:
        settings=settings_for(plan,name)
        assert isinstance(settings.model,kind) and settings.train_gestures==tuple(signs)
        assert settings.background_windows==10 and settings.model.pooling=='segments'


def test_snapshot_guard_rejects_live_execution_and_changed_files(tmp_path,monkeypatch):
    import gesture.experiment_batch as mod
    out=tmp_path/'batch';snapshot=out/'source_snapshot';source=snapshot/'src/gesture/experiment_batch.py'
    source.parent.mkdir(parents=True);source.write_text('frozen')
    suite=tmp_path/'suite';suite.mkdir();(suite/'suite.json').write_text('{}')
    plan={'snapshot_sha256':{'src/gesture/experiment_batch.py':digest(source)},
          'suites':{'validation':str(suite)},'suite_sha256':{'validation':digest(suite/'suite.json')}}
    with pytest.raises(RuntimeError,match='frozen source'):guard(out,plan)
    monkeypatch.setattr(mod,'__file__',str(source));guard(out,plan)
    source.write_text('changed')
    with pytest.raises(ValueError,match='Frozen source changed'):guard(out,plan)


def test_duplicate_jobs_fail_before_output_creation(tmp_path):
    spec=tmp_path/'spec.json';spec.write_text(json.dumps({'jobs':[{'id':'a'},{'id':'a'}]}))
    with pytest.raises(ValueError,match='uniquely named'):prepare(spec,tmp_path/'out')
    assert not (tmp_path/'out').exists()
