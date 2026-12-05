"""Clarify sampled persistence timing and preserve true playback duration in GIFs."""

import dataclasses

import numpy as np
import pytest

from gesture.detection_replay import gif_delays,match_runs
from gesture.evaluation import EvalSettings,ScoredStream


def sampled_matches():
    settings=EvalSettings(gestures=("NORTH",),score_stride=2,persistence_s=.2)
    distances=np.ones((10,1))
    distances[2:5]=.1
    return ScoredStream("s","d",("NORTH",),np.arange(2,22,2),distances,
                        np.array([[0,0,20]]),np.ones(10),20,settings)


def test_three_matches_span_four_raw_frames_not_six():
    stream=sampled_matches()
    runs=match_runs(stream,.5,"NORTH")
    assert runs.tolist()==[0,0,1,2,3,0,0,0,0,0]
    first=stream.ends[np.flatnonzero(runs==1)[0]]-1
    fired=stream.ends[np.flatnonzero(runs==3)[0]]-1
    assert (first,fired)==(5,9)
    assert (fired-first)/30==pytest.approx(2/15)
    assert stream.settings.persistence_s==.2


def test_hand_gate_resets_counter():
    stream=sampled_matches()
    presence=stream.recent_presence.copy()
    presence[3]=0
    runs=match_runs(dataclasses.replace(stream,recent_presence=presence),.5,"NORTH")
    assert runs[2:5].tolist()==[1,0,1]
    assert not (runs==3).any()


@pytest.mark.parametrize("speed,duration",[(1.,3000),(.5,6000)])
def test_gif_quantization_preserves_total_playback_time(speed,duration):
    delays=gif_delays(90,speed)
    assert len(delays)==90 and sum(delays)==duration
    assert all(t>0 and t%10==0 for t in delays)


@pytest.mark.parametrize("frames,speed",[(0,1),(-1,1),(90,0),(90,float("nan"))])
def test_invalid_gif_timing_rejected(frames,speed):
    with pytest.raises(ValueError):
        gif_delays(frames,speed)
