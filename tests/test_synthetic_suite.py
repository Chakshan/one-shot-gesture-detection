"""Fixed suite selection, paired source integrity, mixed vocabularies and honest reuse counts."""

import dataclasses
import json
import itertools
from collections import Counter

import numpy as np
import pytest
import torch

from test_synthetic import frozen_example,sources
from gesture.data.audit import audit,write_audit
from gesture.data.recording import VideoInfo,list_videos,load_recording,save_recording,save_video_index
from gesture.data.synthetic import ExampleSettings,Sources,build
from gesture.data.synthetic_suite import balanced_pairs,choose_pairs,eligible_pairs,generate_suite,merge_ranges,source_usage
from gesture.data.synthetic_selection import SelectionHistory
from gesture.encoder.models import build_model
from gesture.encoder.models.conv import ConvSettings
from gesture.encoder.presets import PRESETS
from gesture.encoder.settings import EncoderSettings
from gesture.evaluation import EvalSettings,ScoredStream,evaluate
from gesture.synthetic_detection import evaluate_pooled,select_operating_points,threshold_sweep
from gesture.synthetic_suite_detection import evaluate_suite,read_suite


@pytest.fixture
def suite_sources(frozen_example,tmp_path):
    original,dirs=frozen_example
    pools=json.loads((original/"splits.json").read_text())["asl"]["gestures"]
    pools["val"]=list(PRESETS["asl_val"][:16])
    videos=list_videos(dirs["asl"])
    template=load_recording("A_val1_1","raw",dirs["asl"])
    for person in range(5):
        for i,code in enumerate(pools["val"]):
            if person<2 and i<12:
                continue
            # Labels need a sufficiently wide unicode dtype for longer glosses.
            labels=np.array(["A00",code,"A00"])
            rec=dataclasses.replace(template,video=f"A_val{person}_{i}",subject=f"A_val{person}",labels=labels)
            save_recording(rec,"raw",dirs["asl"])
            videos.append(VideoInfo(rec.video,rec.subject,"val",rec.num_frames))
    save_video_index(videos,dirs["asl"])
    protocol=tmp_path/"suite_protocol"
    result=audit(dirs,validation_subjects=1,pools=pools)
    assert result.report["ready"]
    write_audit(result,protocol)
    return protocol,dirs


def test_pair_selection_covers_people_without_model_scores_and_is_order_invariant(suite_sources):
    protocol,dirs=suite_sources
    instances=Sources(protocol,dirs).asl_instances()
    pairs=choose_pairs(instances)
    assert pairs==choose_pairs(instances[::-1])
    assert len(pairs)==3
    assert len({p[k]for p in pairs for k in ("demo_subject","stream_subject")})==5
    assert len({p["stream_subject"]for p in pairs})==3
    assert all(p["common_signs"]>=10 and p["demo_subject"]!=p["stream_subject"]for p in pairs)


def test_expanded_pairs_balance_people_and_respect_ten_way_limits():
    # The two smaller sign inventories overlap by only four signs, like the real pool's constraint.
    inventories={"a":range(12),"b":range(20),"c":range(20),"d":range(20),"e":range(8,20)}
    instances=[{"subject":p,"label":str(i),"support_eligible":True}
               for p,labels in inventories.items() for i in labels]
    assert len(eligible_pairs(instances,5))==18
    assert len(eligible_pairs(instances,10))==12
    five=balanced_pairs(instances,5)
    assert five==balanced_pairs(instances[::-1],5)
    for role in ("demo_subject","stream_subject"):
        counts=Counter(p[role] for p in five)
        assert set(counts)==set(inventories) and sorted(counts.values())==[2,2,2,3,3]
    ten=balanced_pairs(instances,10)
    assert ten==eligible_pairs(instances,10)
    assert {p["stream_subject"] for p in ten}=={"b","c","d"}
    with pytest.raises(ValueError,match="found 12"):
        balanced_pairs(instances,10,count=13)


def test_regular_pair_solver_matches_exhaustive_objective_and_scales_to_test_pool():
    instances=[{"subject":p,"label":str(i),"support_eligible":True} for p in "abcd" for i in range(16)]
    eligible=eligible_pairs(instances,10)
    def rank(group):
        streams=Counter(p['stream_subject'] for p in group);demos=Counter(p['demo_subject'] for p in group)
        return tuple(sorted(streams[p] for p in 'abcd')),tuple(sorted(demos[p] for p in 'abcd')),sum(p['common_signs'] for p in group)
    expected=list(max(itertools.combinations(eligible,4),key=rank))
    assert balanced_pairs(instances,10,count=4)==expected
    instances=[{"subject":p,"label":str(i),"support_eligible":True} for p in "abcdef" for i in range(16)]
    pairs=balanced_pairs(instances,10)
    assert len(pairs)==12 and pairs==balanced_pairs(instances[::-1],10)
    for role in ('demo_subject','stream_subject'):
        assert sorted(Counter(p[role] for p in pairs).values())==[2]*6


def test_coverage_selection_prefers_less_used_signs_and_recordings():
    history=SelectionHistory()
    history.target_signs.update({"a":3,"b":1})
    history.distractor_signs.update({"a":0,"b":8})
    assert history.labels(["a","b","c"],2,"P","target",np.random.default_rng(0))==["c","b"]
    assert set(history.labels(["a","b","c"],2,"P","distractor",np.random.default_rng(0)))=={"a","c"}
    history.person_signs["P","x","target"]=2
    assert history.labels(["x","y"],1,"P","target",np.random.default_rng(0))==["y"]
    history.recordings["used"]=1
    assert history.recording([{"video":"used"},{"video":"new"}],np.random.default_rng(0))["video"]=="new"


def test_expanded_suite_has_24_reproducible_cases_with_five_second_buffers(suite_sources,tmp_path):
    protocol,dirs=suite_sources
    one,two=tmp_path/"expanded_one",tmp_path/"expanded_two"
    a=generate_suite(one,protocol,dirs,layout="expanded")
    b=generate_suite(two,protocol,dirs,layout="expanded")
    assert a==b and a["suite_version"]==2 and len(a["cases"])==24
    assert Counter(c["ways"] for c in a["cases"].values())=={5:12,10:12}
    assert sum(c["seconds_per_condition"] for c in a["cases"].values())==36*60
    assert a["coverage"]["all"]["target_events_per_condition"]==180
    assert not a["coverage"]["all"]["available_signs_not_used_as_targets"]
    assert len(a["coverage"]["5way"]["stream_cases_by_person"])==5
    assert a["coverage"]["all"]["target_events_below_demo_presence_rule"]>0
    assert {p.relative_to(one):p.read_bytes() for p in one.rglob("*") if p.is_file()}=={
        p.relative_to(two):p.read_bytes() for p in two.rglob("*") if p.is_file()}
    _,cases=read_suite(one,protocol,dirs)
    from gesture.config import FPS
    from gesture.encoder.models.tcn import TCNSettings
    assert TCNSettings().receptive_field/FPS<5
    for case in cases.values():
        m=case["manifest"]
        assert m["settings"]["replacement_margin_s"]==5
        targets=[p for p in m["streams"]["mixed"] if p["kind"]=="target"]
        for slot in m["replacement_slots"]:
            distances=[max(slot["start"]-p["end"],p["start"]-slot["end"]) for p in targets]
            assert min(distances)>=5*FPS
        control,mixed=case["recordings"]["control"],case["recordings"]["mixed"]
        # Full default-TCN history plus the existing 0.5s late-detection grace is unchanged.
        for row in case["timeline"]["mixed"]:
            if row["activity"]=="target":
                a=max(0,row["start"]-TCNSettings().receptive_field)
                b=min(control.num_frames,row["end"]+round(.5*FPS))
                np.testing.assert_equal(control.landmarks[a:b],mixed.landmarks[a:b])
                np.testing.assert_array_equal(control.present[a:b],mixed.present[a:b])
    with pytest.raises(FileExistsError):
        generate_suite(one,protocol,dirs,layout="expanded")


def test_explicit_ten_way_case_keeps_poor_tracking_and_rates(suite_sources):
    protocol,dirs=suite_sources
    src=Sources(protocol,dirs)
    # Stream signer 0 has low tracking in its original twelve signs; no stream filter is allowed.
    streams,timelines,m=build(src,ExampleSettings(ways=10,seconds=120,distractor_events=4,
                                                demo_subject="A_val1",stream_subject="A_val0"))
    assert len(m["demonstrations"])==10
    assert len(m["replacement_slots"])==4
    assert streams["control"].num_frames==streams["mixed"].num_frames==3600
    targets=[r for r in timelines["control"]if r["activity"]=="target"]
    assert len(targets)==10 and targets[2]["start"]-targets[1]["end"]==9
    assert any(streams["control"].present[r["start"]:r["end"]].mean()<.7 for r in targets)
    assert {r["label"]for r in timelines["mixed"]if r["activity"]=="distractor"}.isdisjoint(m["vocabulary"])
    with pytest.raises(ValueError,match="no requested validation signer pair"):
        build(src,ExampleSettings(demo_subject="A_val0",stream_subject="A_val1"))


def test_suite_is_reproducible_and_has_six_paired_cases(suite_sources,tmp_path):
    protocol,dirs=suite_sources
    one,two=tmp_path/"one",tmp_path/"two"
    a=generate_suite(one,protocol,dirs)
    b=generate_suite(two,protocol,dirs)
    assert a==b
    assert len(a["case_order"])==6
    assert [a["cases"][k]["ways"]for k in a["case_order"]]==[5,10]*3
    assert sum(c["seconds_per_condition"]for c in a["cases"].values())==540
    assert a["source_usage"]["ipn"]["source_minutes_used_in_multiple_cases"]>0
    assert {p.relative_to(one):p.read_bytes()for p in one.rglob("*")if p.is_file()}=={
        p.relative_to(two):p.read_bytes()for p in two.rglob("*")if p.is_file()}
    loaded,cases=read_suite(one,protocol,dirs)
    assert list(cases)==a["case_order"] and loaded==a
    with pytest.raises(FileExistsError):
        generate_suite(one,protocol,dirs)
    path=one/a["cases"][a["case_order"][0]]["path"]/"case_manifest.json"
    path.write_text(path.read_text()+"\n")
    with pytest.raises(ValueError,match="differs from frozen suite"):
        read_suite(one,protocol,dirs)


def test_reuse_counts_collapse_paired_sharing_before_counting_cross_case_overlap():
    class SourcesStub:
        rows={('ipn','v'):{'subject':'I','sha256':'hash'}}
    part=lambda a,b:{"dataset":"ipn","video":"v","kind":"nog","source_start":a,"source_end":b}
    cases={"one":{"streams":{"control":[part(0,30)],"mixed":[part(0,30)]},"demonstrations":[]},
           "two":{"streams":{"control":[part(15,45)],"mixed":[part(15,45)]},"demonstrations":[]}}
    rows,summary=source_usage(cases,SourcesStub())
    row=rows[0]
    assert row["exposed_frames_including_pair_sharing"]==120
    assert row["case_union_frames"]==60 and row["unique_source_frames"]==45
    assert row["source_frames_in_multiple_cases"]==15 and row["extra_frame_uses_across_cases"]==15
    assert merge_ranges([[5,10],[0,7],[15,20]])==[[0,10],[15,20]]


def test_mixed_vocabulary_pooling_preserves_shared_rules_and_weights_by_events():
    def stream(ways,seconds):
        settings=EvalSettings(gestures=tuple(f"g{i}"for i in range(ways)))
        ends=np.arange(2,seconds*30+1,2)
        distances=np.ones((len(ends),ways))
        distances[10:13,0]=.1
        instances=np.array([[i,15+i*20,30+i*20]for i in range(ways)])
        return ScoredStream(str(ways),"d",settings.gestures,ends,distances,instances,np.ones(len(ends)),seconds*30,settings)
    small,large=stream(5,60),stream(10,120)
    result=evaluate_pooled([small,large],.5)
    assert result.true_positives==2 and result.misses==13 and result.minutes==3
    assert result.recall==pytest.approx(2/15)
    with pytest.raises(ValueError,match="except their registered vocabularies"):
        evaluate_pooled([small,dataclasses.replace(large,settings=dataclasses.replace(large.settings,grace_s=.2))],.5)
    points=select_operating_points(threshold_sweep([small,large]),(0.,1.))
    assert set(points)=={"max_f1","budget_0","budget_1"}


def test_suite_evaluation_uses_one_threshold_and_cache_without_new_inference(suite_sources,tmp_path,monkeypatch):
    protocol,dirs=suite_sources
    suite=tmp_path/"suite"
    generate_suite(suite,protocol,dirs)
    settings=EncoderSettings(train_gestures=tuple(json.loads((protocol/"splits.json").read_text())["asl"]["gestures"]["train"]),
                             model=ConvSettings(width=8,embedding_dim=8,dilations=(1,)))
    model=build_model(settings.model)
    run=tmp_path/"run";run.mkdir()
    torch.save({"model":model.state_dict(),"model_type":"ConvSettings","settings":dataclasses.asdict(settings),"step":0},run/"step_00000.pt")
    # Known deterministic scores exercise the full six-case aggregation without expensive inference.
    def score_fixture(detector,recs,demos,settings):
        detector.register(demos)
        out=[]
        for condition,rec in recs.items():
            ends=np.arange(2,rec.num_frames+1,2)
            distances=np.full((len(ends),len(demos)),2.)
            instances=np.array([(settings.gestures.index(str(c)),int(a),int(b))for c,(a,b)in zip(rec.labels,rec.bounds)if c in demos])
            for k,a,b in instances:
                indices=np.flatnonzero((ends-1>=a)&(ends-1<b))[:3]
                distances[indices,k]=.1
            out.append(ScoredStream(condition,"d",settings.gestures,ends,distances,instances,np.ones(len(ends)),rec.num_frames,settings))
        return out
    import gesture.synthetic_suite_detection as mod
    monkeypatch.setattr(mod,"score_pair",score_fixture)
    first=tmp_path/"results"
    result=evaluate_suite(suite,first,run,protocol,dirs,step=0,budgets=(0.,))
    for policies in result.values():
        for policy,point in policies.items():
            assert len(point["cases"])==6
            pooled=next(r for r in point["aggregates"]if r["group"]=="all"and r["condition"]=="pooled")
            assert pooled["true_positives"]==90 and pooled["misses"]==0 and pooled["minutes"]==18
    import csv
    with (first/"operating_points.csv").open()as f:
        rows=list(csv.DictReader(f))
    for method in ("dtw","encoder"):
        for policy in ("max_f1","budget_0"):
            assert len({r["threshold"]for r in rows if r["method"]==method and r["policy"]==policy})==1
    monkeypatch.setattr(mod,"score_pair",lambda *a,**k:pytest.fail("cache reran inference"))
    assert evaluate_suite(suite,tmp_path/"cached",run,protocol,dirs,step=0,budgets=(0.,),scores_from=first)==result
    # A different checkpoint can reuse DTW, while encoder scoring must still execute.
    other=tmp_path/"other_run";other.mkdir()
    with torch.no_grad():
        next(model.parameters()).add_(.1)
    torch.save({"model":model.state_dict(),"model_type":"ConvSettings","settings":dataclasses.asdict(settings),"step":0},other/"step_00000.pt")
    def only_encoder(detector,*args):
        assert isinstance(detector,mod.EncoderDetector),"shared DTW baseline reran inference"
        return score_fixture(detector,*args)
    monkeypatch.setattr(mod,"score_pair",only_encoder)
    assert evaluate_suite(suite,tmp_path/"shared",other,protocol,dirs,step=0,budgets=(0.,),dtw_from=first)==result
    config_path=first/"config.json"
    original=config_path.read_text()
    bad=json.loads(original);bad["cache_key"]["suite_sha256"]="different suite"
    config_path.write_text(json.dumps(bad))
    with pytest.raises(ValueError,match="shared DTW scores differ"):
        evaluate_suite(suite,tmp_path/"bad_context",other,protocol,dirs,step=0,dtw_from=first)
    config_path.write_text(original)
    (first/"scores_dtw.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError,match="shared DTW score archive"):
        evaluate_suite(suite,tmp_path/"bad_dtw",other,protocol,dirs,step=0,dtw_from=first)
    with pytest.raises(ValueError,match="score file differs"):
        evaluate_suite(suite,tmp_path/"bad",run,protocol,dirs,step=0,budgets=(0.,),scores_from=first)
    assert not (tmp_path/"bad").exists()
