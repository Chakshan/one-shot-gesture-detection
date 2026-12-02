"""Matched ASL episodes with frozen NOG membership and episode-relative ASL negatives.

The legacy sampler remains unchanged. This opt-in sampler separates foreground selection /
augmentation from negative RNGs. Both policies draw identical foreground episodes and NOG
candidates. Mixed retains the first five NOG candidates and adds five other training signs.
Neither policy labels an ASL sign permanently as background. Negative loss remains a mean
over ten windows. Source hashes, subjects and allowed NOG ranges are checked before training.
"""

import csv
import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np

from gesture.data.audit import check_disjoint,digest
from gesture.data.recording import recording_path,video_index_path
from gesture.encoder.sampler import EpisodeSampler,WindowSource,augment
from gesture.encoder.presets import asl_family


class ControlledSampler:
    def __init__(self,recordings,background,settings,seed,policy="nog"):
        if policy not in ("nog","mixed"):
            raise ValueError("negative policy must be nog or mixed")
        if settings.background_windows!=10 or not settings.featurizer.uses_seconds:
            raise ValueError("controlled comparison requires ten negatives and duration-based windows")
        if policy=="mixed" and len(settings.train_gestures)<=settings.episode_gestures:
            raise ValueError("mixed negatives need training signs outside the current episode")
        self.settings,self.policy=settings,policy
        self.target=EpisodeSampler(recordings,dataclasses.replace(settings,background_windows=0),
                                   np.random.default_rng([seed,0]),background)
        self.nog=EpisodeSampler(recordings,settings,np.random.default_rng([seed,1]),background)
        self.duration_rng=np.random.default_rng([seed,2])
        self.asl_rng=np.random.default_rng([seed,3])
        self.negative_augmentation_rng=np.random.default_rng([seed,4])
        self.last_negatives=[]
        self.provenance={}

    def sample(self):
        ep=self.target.sample()
        durations=[s.seconds for s in ep.support_sources]
        nog_sources=[]
        for _ in range(10):
            seconds=durations[int(self.duration_rng.integers(len(durations)))]
            i,end=self.nog._background_end(seconds)
            nog_sources.append((self.nog.bg_recs[i],end,seconds,"nog","NOG"))
        chosen=nog_sources if self.policy=="nog" else nog_sources[:5]
        if self.policy=="mixed":
            codes=[c for c in self.settings.train_gestures if c not in ep.gestures]
            for _ in range(5):
                code=codes[int(self.asl_rng.integers(len(codes)))]
                candidates=self.target.queries[code]
                i,_,end=candidates[int(self.asl_rng.integers(len(candidates)))]
                seconds=durations[int(self.asl_rng.integers(len(durations)))]
                chosen.append((self.target.recs[i],end,seconds,"asl",code))
        features,masks,sources=[],[],[]
        self.last_negatives=[]
        for rec,end,seconds,kind,label in chosen:
            x,mask=self.settings.featurizer(rec,np.array([end]),seconds)
            features.append(x);masks.append(mask)
            sources.append(WindowSource(rec.video,end,seconds))
            self.last_negatives.append({"video":rec.video,"subject":rec.subject,"end":end,
                                        "seconds":seconds,"kind":kind,"label":label})
        features,masks=np.concatenate(features),np.concatenate(masks)
        augment(features,masks,self.settings,self.negative_augmentation_rng)
        return dataclasses.replace(ep,background=features,background_mask=masks,background_sources=tuple(sources))


class FrozenSamplerFactory:
    def __init__(self,protocol:Path,policy="nog",verify_hashes=True):
        self.protocol,self.policy,self.verify_hashes=Path(protocol),policy,verify_hashes

    def __call__(self,pool,training,settings,seed):
        m=json.loads((self.protocol/"splits.json").read_text())
        if m["source"]!="raw" or pool.source!="raw" or settings.asl_split!="signers" or settings.asl_trim is not None:
            raise ValueError("controlled training requires raw untrimmed signer-split data")
        if set(training)!={"asl"} or not set(settings.train_gestures)<=set(m["asl"]["gestures"]["train"]):
            raise ValueError("controlled training must use only frozen ASL training signs")
        for dataset in ("asl","ipn"):
            check_disjoint(m[dataset]["subjects"],dataset+" subjects")
        check_disjoint(m["asl"]["gestures"],"ASL signs")
        check_disjoint({s:[asl_family(c)for c in codes]for s,codes in m["asl"]["gestures"].items()},"ASL families")
        with (self.protocol/"recordings.csv").open()as f:
            rows={(r["dataset"],r["video"]):r for r in csv.DictReader(f)}
        for dataset in ("asl","ipn"):
            fingerprint=hashlib.sha256()
            for (name,video),row in sorted(rows.items()):
                if name==dataset:
                    fingerprint.update(f"{video}\0{row['sha256']}\n".encode())
            if fingerprint.hexdigest()!=m[dataset]["recordings_sha256"]:
                raise ValueError("source inventory differs from frozen protocol")
        from gesture.data.datasets import dataset_dir
        allowed=set(m["asl"]["recordings"]["train"])
        recs=[r for r in training["asl"]if r.video in allowed]
        if {r.video for r in recs}!=allowed:
            raise ValueError("frozen ASL training recordings are missing from training pool")
        background=pool.get("ipn",m["ipn"]["subjects"]["train"])
        if {r.video for r in background}!=set(m["ipn"]["recordings"]["train"]):
            raise ValueError("NOG source membership differs from frozen training split")
        h=hashlib.sha256()
        for dataset,group in (("asl",recs),("ipn",background)):
            folder=dataset_dir(dataset,pool.data_dirs)
            if digest(video_index_path(folder))!=m[dataset]["index_sha256"]:
                raise ValueError("source index differs from frozen protocol")
            for rec in group:
                row=rows[dataset,rec.video]
                if row["protocol_split"]!="train" or row["subject"]!=rec.subject or rec.subject not in m[dataset]["subjects"]["train"]:
                    raise ValueError("training source crosses frozen subject split")
                if self.verify_hashes and digest(recording_path(rec.video,"raw",folder))!=row["sha256"]:
                    raise ValueError("training source hash differs from frozen protocol")
                h.update(f"{dataset}/{rec.video}\0{row['sha256']}\n".encode())
                if dataset=="ipn":
                    actual=[[int(a),int(b)]for label,(a,b)in zip(rec.labels,rec.bounds)if label=="NOG"]
                    if actual!=m["ipn"]["nog_segments"].get(rec.video,[]):
                        raise ValueError("NOG bounds differ from authorized training ranges")
        sampler=ControlledSampler(recs,background,settings,seed,self.policy)
        sampler.provenance={"policy":self.policy,"protocol_sha256":digest(self.protocol/"splits.json"),
                            "source_membership_sha256":h.hexdigest(),"source_hashes_verified":self.verify_hashes,
                            "asl_recordings":len(recs),"asl_subjects":sorted({r.subject for r in recs}),
                            "nog_recordings":len(background),"nog_subjects":sorted({r.subject for r in background}),
                            "negative_windows":{"nog":10 if self.policy=="nog"else 5,"asl":0 if self.policy=="nog"else 5},
                            "foreground_rng":"independent of negative policy; same seed, selection and augmentation",
                            "nog_candidates":"ten drawn per episode for both policies; mixed keeps first five"}
        return sampler
