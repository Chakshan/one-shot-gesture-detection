"""Matched foregrounds, frozen membership and finite optimization for controlled negatives."""

import dataclasses
import json

import numpy as np
import pytest
import torch

from test_audit import sources
from gesture.data.audit import audit,write_audit
from gesture.data.recording import VideoInfo,list_videos,load_recording,save_recording,save_video_index
from gesture.encoder.controlled import ControlledSampler,FrozenSamplerFactory
from gesture.encoder.eval_sets import episode_settings,standard_sets
from gesture.encoder.losses import background_loss,prototype_loss
from gesture.encoder.models import build_model
from gesture.encoder.models.conv import ConvSettings
from gesture.encoder.presets import PRESETS
from gesture.encoder.sampler import RecordingPool
from gesture.encoder.settings import EncoderSettings,augmentation
from gesture.encoder.train import TrainSettings,embed,load_checkpoint,to_tensors,train


@pytest.fixture
def controlled(sources,tmp_path):
    dirs,pools=sources
    # The trainer's unchanged checkpoint-selection set uses the full 50-sign ASL pool.
    videos=list_videos(dirs["asl"])
    for person in (0,1):
        template=load_recording(f"A_val{person}_1","raw",dirs["asl"])
        for i,code in enumerate(PRESETS["asl_val"][12:],start=12):
            rec=dataclasses.replace(template,video=f"A_val{person}_{i}",labels=np.array(["A00",code,"A00"]))
            save_recording(rec,"raw",dirs["asl"])
            videos.append(VideoInfo(rec.video,rec.subject,"val",rec.num_frames))
    save_video_index(videos,dirs["asl"])
    pools["val"]=list(PRESETS["asl_val"])
    protocol=tmp_path/"protocol"
    write_audit(audit(dirs,pools=pools,validation_subjects=1),protocol)
    settings=EncoderSettings(train_gestures=tuple(pools["train"]),model=ConvSettings(width=8,embedding_dim=8,dilations=(1,)))
    return dirs,protocol,settings


def make(controlled,policy,settings=None):
    dirs,protocol,base=controlled
    settings=settings or base
    pool=RecordingPool(settings,data_dirs=dirs)
    return FrozenSamplerFactory(protocol,policy)(pool,pool.training(),settings,0)


def test_both_policies_match_foregrounds_even_with_augmentation(controlled):
    settings=dataclasses.replace(controlled[2],**augmentation("all"))
    nog,mixed=make(controlled,"nog",settings),make(controlled,"mixed",settings)
    for _ in range(12):
        a,b=nog.sample(),mixed.sample()
        assert a.gestures==b.gestures and a.support_sources==b.support_sources and a.query_sources==b.query_sources
        for field in ("support","support_mask","query","query_mask"):
            np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
        assert a.background_sources[:5]==b.background_sources[:5]
        assert a.background.shape==b.background.shape==(10,32,44)
        assert [r["kind"]for r in mixed.last_negatives]==["nog"]*5+["asl"]*5
        assert all(r["label"]not in b.gestures for r in mixed.last_negatives if r["kind"]=="asl")


def test_only_frozen_subjects_and_contained_nog_windows(controlled):
    dirs,protocol,_=controlled
    m=json.loads((protocol/"splits.json").read_text())
    sampler=make(controlled,"mixed")
    for _ in range(20):
        ep=sampler.sample()
        for r in sampler.last_negatives:
            dataset="ipn"if r["kind"]=="nog"else"asl"
            assert r["subject"]in m[dataset]["subjects"]["train"]
            assert r["video"]in m[dataset]["recordings"]["train"]
            if dataset=="ipn":
                assert any(a<=r["end"]-round(r["seconds"]*30)<r["end"]<=b
                           for a,b in m["ipn"]["nog_segments"][r["video"]])
    assert sampler.provenance["source_hashes_verified"]
    assert len(sampler.provenance["nog_subjects"])==2


@pytest.mark.parametrize("policy",["nog","mixed"])
def test_losses_and_gradients_are_finite_and_checkpoint_loads(controlled,tmp_path,policy):
    dirs,protocol,settings=controlled
    sampler=make(controlled,policy)
    model=build_model(settings.model)
    support,query,bg=embed(model,to_tensors([sampler.sample(),sampler.sample()],torch.device("cpu")))
    loss=prototype_loss(support,query,10)+.3*background_loss(support,bg,1)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is None or torch.isfinite(p.grad).all()for p in model.parameters())
    run=tmp_path/policy
    ts=TrainSettings(steps=2,episodes_per_step=2,validate_every=2,validation_episodes=2,background_weight=.3)
    trained=train(settings,ts,run,data_dirs=dirs,device=torch.device("cpu"),
                  sampler_factory=FrozenSamplerFactory(protocol,policy),run_metadata={"controlled":True})
    restored,saved=load_checkpoint(run/"step_00002.pt")
    assert saved==settings
    config=json.loads((run/"settings.json").read_text())
    assert config["sampler"]["policy"]==policy and config["experiment"]["controlled"]
    assert json.loads((run/"progress.json").read_text())["step"]==2
    for a,b in zip(trained.parameters(),restored.parameters()):
        torch.testing.assert_close(a,b)


def test_source_or_membership_changes_fail_closed(controlled):
    dirs,protocol,settings=controlled
    m=json.loads((protocol/"splits.json").read_text())
    m["ipn"]["subjects"]["train"].append(m["ipn"]["subjects"]["val"][0])
    (protocol/"splits.json").write_text(json.dumps(m))
    with pytest.raises(ValueError,match="overlap"):
        make(controlled,"nog")


def test_unknown_policy_and_missing_extra_signs_are_rejected(controlled):
    with pytest.raises(ValueError,match="policy"):
        make(controlled,"unknown")
    settings=dataclasses.replace(controlled[2],train_gestures=controlled[2].train_gestures[:5])
    with pytest.raises(ValueError,match="outside the current episode"):
        make(controlled,"mixed",settings)
