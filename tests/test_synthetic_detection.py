"""Continuous detection parity, causality, paired thresholds and cache integrity."""

import dataclasses
import json

import numpy as np
import pytest
import torch

from test_synthetic import frozen_example, sources
from gesture.data.synthetic import ExampleSettings, Sources, write_example
from gesture.data.recording import load_recording
from gesture.dtw import DTWDetector
from gesture.encoder.detector import EncoderDetector
from gesture.encoder.models import build_model
from gesture.encoder.models.conv import ConvSettings
from gesture.encoder.settings import EncoderSettings
from gesture.evaluation import EvalSettings, ScoredStream, evaluate
from gesture.synthetic_detection import (evaluate_example, evaluate_pooled, event_details, load_example, load_scores, metrics, save_scores,
                                         score_pair, select_operating_points, threshold_sweep)


def crafted_stream():
    settings = EvalSettings(gestures=("A","B"),score_stride=1,persistence_s=.1)
    distances = np.full((120,2),2.,dtype=np.float64)
    for first,k in ((20,0),(26,0),(60,0),(90,1)):
        distances[first:first+3,k] = .1
    stream = ScoredStream("control","demo",("A","B"),np.arange(1,121),distances,
                          np.array([[0,20,30],[1,55,70]]),np.ones(120),120,settings)
    rows = [("nog","NOG",0,20),("target","A",20,30),("nog","NOG",30,55),
            ("target","B",55,70),("idle","A00",70,90),("distractor","X",90,100),("nog","NOG",100,120)]
    timeline = [dict(activity=c,label=l,start=a,end=b)for c,l,a,b in rows]
    return stream,timeline,[{"start":0},{"start":60},{"start":90}]


def test_attribution_preserves_duplicate_wrong_class_and_background_counts():
    stream,timeline,parts = crafted_stream()
    events,misses = event_details(stream,.5,timeline,parts)
    assert [e["reason"]for e in events] == ["correct","duplicate","wrong_class","background"]
    assert [e["actual_activity"]for e in events] == ["target","target","target","distractor"]
    assert [e["near_join"]for e in events] == [False,False,True,True]
    assert len(misses)==1 and misses[0]["gesture"]=="B"
    r=evaluate([stream],.5)
    assert (r.true_positives,r.false_positives,r.misses)==(1,3,1)


def test_grace_tp_during_next_target_is_flagged_without_changing_matching():
    stream,_,parts=crafted_stream()
    d=np.full_like(stream.distances,2.)
    d[35:38,0]=.1  # A ends at 30; a late A fires at 37 during B, still inside A's grace.
    stream=dataclasses.replace(stream,distances=d,instances=np.array([[0,20,30],[1,35,55]]))
    timeline=[dict(activity=c,label=l,start=a,end=b)for c,l,a,b in
              [("nog","NOG",0,20),("target","A",20,30),("nog","NOG",30,35),
               ("target","B",35,55),("nog","NOG",55,120)]]
    events,misses=event_details(stream,.5,timeline,parts)
    assert len(events)==1 and events[0]["outcome"]=="tp" and events[0]["tp_during_other_target"]
    assert events[0]["predicted"]=="A" and events[0]["actual_label"]=="B"
    assert len(misses)==1


def test_presence_gate_prevents_events_without_removing_missed_targets():
    stream,timeline,parts=crafted_stream()
    stream=dataclasses.replace(stream,recent_presence=np.zeros(120))
    events,misses=event_details(stream,.5,timeline,parts)
    assert not events and len(misses)==2
    assert all(r["reason"]=="no_hand_eligible_steps"for r in misses)


def test_exact_sweep_handles_strict_boundary_reject_all_and_nonmonotone_counts():
    stream,_,_=crafted_stream()
    sweep=threshold_sweep([stream])
    boundary=next(r for r in sweep if r["threshold"]==.1)
    above=next(r for r in sweep if r["threshold"]==np.nextafter(.1,np.inf))
    assert boundary["true_positives"]==0 and above["true_positives"]==1
    assert sweep[0]["threshold"]==0 and sweep[0]["false_positives"]==0
    assert sweep[-1]["threshold"]>2
    points=select_operating_points(sweep,(0.,1.))
    assert points["budget_0"]==0
    assert points["max_f1"]==above["threshold"]


@pytest.mark.parametrize("persistence",[1,2,3,5])
@pytest.mark.parametrize("seed",[0,1,2])
def test_interval_sweep_matches_reference_at_every_boundary(persistence,seed):
    rng=np.random.default_rng(seed)
    streams=[]
    for n in (3,60):
        settings=EvalSettings(gestures=("a","b","c"),persistence_s=persistence*2/30)
        distances=rng.choice([0.,.1,.2,.5,1.,np.inf],size=(n,3))
        presence=(rng.random(n)>.2).astype(float)
        streams.append(ScoredStream(str(n),"d",settings.gestures,np.arange(2,2*n+1,2),distances,
                                    np.array([[0,2,20],[1,25,45],[2,50,90]]),presence,2*n,settings))
    for row in threshold_sweep(streams):
        assert {k:v for k,v in row.items() if k!="threshold"}==metrics(evaluate_pooled(streams,row["threshold"]))


def test_sweep_retains_repeated_instance_matching():
    stream,_,_=crafted_stream()
    stream=dataclasses.replace(stream,instances=np.array([[0,20,30],[0,35,55],[1,55,70]]))
    for row in threshold_sweep([stream]):
        assert {k:v for k,v in row.items() if k!="threshold"}==metrics(evaluate_pooled([stream],row["threshold"]))


@pytest.mark.parametrize("budget",[-1,float("inf"),float("nan")])
def test_invalid_budget_rejected(budget):
    stream,_,_=crafted_stream()
    with pytest.raises(ValueError,match="budgets"):
        select_operating_points(threshold_sweep([stream]),(budget,))


def test_score_archive_roundtrip_is_pickle_free(tmp_path):
    stream,_,_=crafted_stream()
    path=tmp_path/"scores.npz"
    save_scores(path,[stream])
    with np.load(path,allow_pickle=False)as f:
        assert all(f[k].dtype.kind!="O"for k in f.files)
    restored=load_scores(path)[0]
    assert restored.settings==stream.settings
    np.testing.assert_array_equal(restored.distances,stream.distances)
    assert evaluate([restored],.5).f1==evaluate([stream],.5).f1


@pytest.fixture
def example_and_run(frozen_example,tmp_path):
    protocol,dirs=frozen_example
    example=tmp_path/"example"
    write_example(Sources(protocol,dirs),ExampleSettings(),example)
    pools=json.loads((protocol/"splits.json").read_text())["asl"]["gestures"]
    settings=EncoderSettings(train_gestures=tuple(pools["train"]),
                             model=ConvSettings(width=8,embedding_dim=8,dilations=(1,2)))
    torch.manual_seed(0)
    model=build_model(settings.model)
    run=tmp_path/"run"
    run.mkdir()
    torch.save({"model":model.state_dict(),"model_type":"ConvSettings","settings":dataclasses.asdict(settings),
                "step":0},run/"step_00000.pt")
    return example,run,protocol,dirs,settings,model


def test_case_metadata_rename_preserves_legacy_loading(example_and_run):
    example,_,protocol,dirs,_,_=example_and_run
    manifest,recordings,timeline,demos=load_example(example,protocol,dirs)
    (example/"case_manifest.json").rename(example/"example.json")
    (example/"stream_annotations.csv").rename(example/"timeline.csv")
    old_manifest,old_recordings,old_timeline,old_demos=load_example(example,protocol,dirs)
    assert old_manifest==manifest and old_timeline==timeline and tuple(old_demos)==tuple(demos)
    for condition in recordings:
        np.testing.assert_equal(old_recordings[condition].landmarks,recordings[condition].landmarks)
    # Partial migrations must fail rather than combining a new manifest with old annotations.
    (example/"case_manifest.json").write_bytes((example/"example.json").read_bytes())
    with pytest.raises(FileNotFoundError):
        load_example(example,protocol,dirs)


def test_encoder_batching_and_both_methods_do_not_read_future_frames(example_and_run):
    example,run,protocol,dirs,settings,model=example_and_run
    manifest=json.loads((example/"case_manifest.json").read_text())
    row=manifest["demonstrations"][0]
    rec=load_recording(row["video"],"raw",example/"demos")
    demos={row["label"]:(rec,row["start"],row["end"])}
    stream=load_recording("control","raw",example)
    lm=stream.landmarks.copy()
    lm[80:]+=1
    future=dataclasses.replace(stream,landmarks=lm)
    ends=np.array([30,40,60])
    for detector in (DTWDetector(),EncoderDetector(model,settings,batch_size=1)):
        detector.register(demos)
        np.testing.assert_allclose(detector.score(stream,ends),detector.score(future,ends),rtol=0,atol=0)
    batched=EncoderDetector(model,settings,batch_size=10)
    batched.register(demos)
    np.testing.assert_allclose(detector.score(stream,ends),batched.score(stream,ends),atol=1e-6)


def test_end_to_end_reuses_cache_and_detects_tampering(example_and_run,tmp_path,monkeypatch):
    example,run,protocol,dirs,_,_=example_and_run
    first=tmp_path/"first"
    kwargs=dict(example=example,run=run,protocol=protocol,data_dirs=dirs,step=0,budgets=(0.,1.))
    result=evaluate_example(out=first,**kwargs)
    assert set(result)=={"dtw","encoder"}
    for policies in result.values():
        for point in policies.values():
            assert set(point["conditions"])=={"control","mixed"}
            assert point["pooled"]["true_positives"]+point["pooled"]["misses"]==10
    import gesture.synthetic_detection as detection
    monkeypatch.setattr(detection,"score_pair",lambda *a,**k:pytest.fail("cache reran inference"))
    second=tmp_path/"second"
    assert evaluate_example(out=second,scores_from=first,**kwargs)==result
    (first/"scores_dtw.npz").write_bytes(b"tampered")
    with pytest.raises(ValueError,match="score file differs"):
        evaluate_example(out=tmp_path/"bad",scores_from=first,**kwargs)
    assert not (tmp_path/"bad").exists()
    with pytest.raises(FileExistsError):
        evaluate_example(out=second,**kwargs)
