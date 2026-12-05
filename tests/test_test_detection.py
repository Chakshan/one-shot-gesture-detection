"""Test sources are isolated and evaluation applies validation thresholds without fitting."""
import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from test_synthetic import frozen_example,sources
from gesture.data.audit import digest,json_text
from gesture.data.synthetic import ExampleSettings,Sources,write_example
from gesture.data.synthetic_suite import source_usage
from gesture.encoder.models import build_model
from gesture.encoder.models.conv import ConvSettings
from gesture.encoder.settings import EncoderSettings
from gesture.evaluation import EvalSettings,ScoredStream
from gesture.synthetic_detection import scoring_code
from gesture.synthetic_suite_detection import read_suite
from gesture.test_detection import POLICIES,export_thresholds,evaluate_test_suite


@pytest.fixture
def test_setup(frozen_example,tmp_path):
    protocol,dirs=frozen_example
    sources=Sources(protocol,dirs,split='test')
    suite=tmp_path/'test_suite';case_id='test_case';case=suite/'cases'/case_id
    m=write_example(sources,ExampleSettings(replacement_margin_s=5),case)
    _,usage=source_usage({case_id:m},sources)
    protocol_hashes={name:digest(protocol/name) for name in ('splits.json','recordings.csv')}
    index={'schema_version':1,'conditions':['control','mixed'],'case_order':[case_id],
           'protocol_sha256':protocol_hashes,'source_usage':usage,'cases':{case_id:{
               'path':'cases/test_case','case_manifest_sha256':digest(case/'case_manifest.json'),
               'ways':5,'seconds_per_condition':60.,'vocabulary':m['vocabulary'],
               'demo_subject':m['demo_subject'],'stream_subject':m['stream_asl_subject']}}}
    (suite/'suite.json').write_text(json_text(index))
    val_suite=tmp_path/'validation_suite';val_suite.mkdir()
    (val_suite/'suite.json').write_text(json_text({'protocol_sha256':protocol_hashes}))
    train_signs=json.loads((protocol/'splits.json').read_text())['asl']['gestures']['train']
    settings=EncoderSettings(train_gestures=tuple(train_signs),model=ConvSettings(width=8,embedding_dim=8,dilations=(1,)))
    model=build_model(settings.model);run=tmp_path/'run';run.mkdir()
    checkpoint=run/'step_00000.pt'
    torch.save({'settings':dataclasses.asdict(settings),'model_type':'ConvSettings','model':model.state_dict(),'step':0},checkpoint)
    (run/'metrics.csv').write_text('step,val_asl_20way_accuracy\n0,0.8\n')
    val=tmp_path/'validation_results';val.mkdir()
    config={'checkpoint_step':0,'budget_rule':'validation recall under FP/min ceilings',
            'cache_key':{'checkpoint_sha256':digest(checkpoint),'suite_sha256':digest(val_suite/'suite.json'),
                         'scoring_code_sha256':scoring_code(),
                         'evaluation_settings':{'validation_case':dataclasses.asdict(EvalSettings())}}}
    (val/'config.json').write_text(json_text(config))
    summary={method:{policy:{'threshold':.2,'aggregates':[{'group':'all','condition':'pooled'}]}
                     for policy in POLICIES} for method in ('encoder','dtw')}
    (val/'summary.json').write_text(json_text(summary))
    thresholds=tmp_path/'thresholds.json'
    export_thresholds(run,val,thresholds,val_suite,protocol)
    return protocol,dirs,suite,run,val,val_suite,thresholds


def test_test_source_membership_is_enforced(test_setup):
    protocol,dirs,suite,*_=test_setup
    sources=Sources(protocol,dirs,split='test')
    for dataset in ('asl','ipn'):
        for split in ('train','val'):
            video=sources.manifest[dataset]['recordings'][split][0]
            with pytest.raises(ValueError,match='not assigned to test'):
                sources.get(dataset,video)
    with pytest.raises(ValueError,match='expected a val example'):
        read_suite(suite,protocol,dirs)
    _,cases=read_suite(suite,protocol,dirs,split='test')
    assert len(cases)==1


def test_test_evaluation_keeps_thresholds_even_when_fp_budget_is_exceeded(test_setup,tmp_path,monkeypatch):
    protocol,dirs,suite,run,_,_,thresholds=test_setup
    import gesture.test_detection as mod
    import gesture.synthetic_detection as validation
    monkeypatch.setattr(validation,'threshold_sweep',lambda *a,**k:pytest.fail('Test fitted thresholds'))
    def score_fixture(detector,recs,demos,settings):
        detector.register(demos);out=[]
        for condition,rec in recs.items():
            ends=np.arange(2,rec.num_frames+1,2)
            d=np.full((len(ends),len(demos)),2.)
            d[:3,0]=.1  # One background FP in each one-minute stream.
            instances=np.array([(settings.gestures.index(str(c)),int(a),int(b))
                                for c,(a,b) in zip(rec.labels,rec.bounds) if c in demos])
            for k,a,b in instances:
                indices=np.flatnonzero((ends-1>=a)&(ends-1<b))[:3];d[indices,k]=.1
            out.append(ScoredStream(condition,'d',settings.gestures,ends,d,instances,np.ones(len(ends)),rec.num_frames,settings))
        return out
    monkeypatch.setattr(mod,'score_pair',score_fixture)
    first=tmp_path/'result'
    result=evaluate_test_suite(suite,first,run,thresholds,protocol,dirs)
    for method in result.values():
        point=method['budget_0.5'];assert point['threshold']==.2
        r=next(r for r in point['aggregates'] if r['group']=='all' and r['condition']=='pooled')
        assert r['true_positives']==10 and r['false_positives']==2 and r['false_positives_per_minute']==1.
    def only_encoder(detector,*args):
        assert isinstance(detector,mod.EncoderDetector)
        return score_fixture(detector,*args)
    monkeypatch.setattr(mod,'score_pair',only_encoder)
    assert evaluate_test_suite(suite,tmp_path/'shared',run,thresholds,protocol,dirs,dtw_from=first)==result
    assert not list(first.glob('*sweep*'))
    assert json.loads((first/'config.json').read_text())['threshold_selection_on_test'] is False


@pytest.mark.parametrize('field,value,message',[
    ('selected_on','test','selected on validation'),
    ('checkpoint_sha256','wrong','checkpoint differs'),
    ('source_splits_sha256','wrong','different source assignments')])
def test_invalid_threshold_certificate_is_rejected_before_output(test_setup,tmp_path,field,value,message):
    protocol,dirs,suite,run,_,_,thresholds=test_setup
    cert=json.loads(thresholds.read_text());cert[field]=value;thresholds.write_text(json_text(cert))
    out=tmp_path/'bad'
    with pytest.raises(ValueError,match=message):evaluate_test_suite(suite,out,run,thresholds,protocol,dirs)
    assert not out.exists()


def test_threshold_export_rejects_a_different_validation_checkpoint(test_setup,tmp_path):
    protocol,_,_,run,val,val_suite,_=test_setup
    p=val/'config.json';config=json.loads(p.read_text());config['cache_key']['checkpoint_sha256']='wrong';p.write_text(json_text(config))
    with pytest.raises(ValueError,match='selected checkpoint'):
        export_thresholds(run,val,tmp_path/'bad.json',val_suite,protocol)
