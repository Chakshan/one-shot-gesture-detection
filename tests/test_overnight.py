"""Overnight queue bounds, no-clobber behavior and frozen source verification."""

import json
from pathlib import Path

import pytest

from gesture.overnight import assert_frozen,atomic_json,configurations,fits,launch,prepare,report
from gesture.data.audit import digest


def test_priority_and_matrix():
    jobs=configurations()
    assert len(jobs)==7 and len({j["id"]for j in jobs})==7
    assert [j["weight"]for j in jobs[:3]]==[0.,.3,.3]
    assert all(j["core"]for j in jobs[:3]) and not any(j["core"]for j in jobs[3:])
    assert {(j["policy"],j["weight"])for j in jobs[1:]}=={(p,w)for p in ("nog","mixed")for w in (.1,.3,1.)}


def test_budget_keeps_evaluation_and_report_reserve():
    assert not fits(3600,2400,600,600)
    assert fits(4000,2400,600,600)
    assert not fits(100,2400,600,600)


def test_atomic_status_and_report_without_completed_jobs(tmp_path):
    state={"status":"running","updated_utc":"now","jobs":[]}
    atomic_json(tmp_path/"status.json",state)
    report(tmp_path,state)
    assert json.loads((tmp_path/"status.json").read_text())==state
    assert (tmp_path/"report.txt").exists() and (tmp_path/"report.html").exists()
    assert not (tmp_path/"status.json.tmp").exists()


def test_source_guard_detects_changes(tmp_path,monkeypatch):
    source=tmp_path/"source.py";source.write_text("original")
    suite=tmp_path/"suite";suite.mkdir();(suite/"suite.json").write_text("{}")
    import gesture.overnight as mod
    monkeypatch.setattr(mod,"REPO_ROOT",tmp_path)
    plan={"source_sha256":{"source.py":digest(source)},"suite":str(suite),"suite_sha256":digest(suite/"suite.json")}
    assert_frozen(plan)
    source.write_text("changed")
    with pytest.raises(ValueError,match="changed after preparation"):
        assert_frozen(plan)


def test_launcher_requires_passed_preflight_and_prevents_duplicate(tmp_path,monkeypatch):
    import gesture.overnight as mod
    monkeypatch.setattr(mod,"assert_frozen",lambda plan:None)
    (tmp_path/"plan.json").write_text("{}")
    (tmp_path/"preflight.json").write_text('{"passed":false}')
    with pytest.raises(ValueError,match="preflight must pass"):
        launch(tmp_path)
    (tmp_path/"preflight.json").write_text('{"passed":true}')
    (tmp_path/"worker.lock").write_text("123")
    with pytest.raises(FileExistsError,match="already launched"):
        launch(tmp_path)


@pytest.mark.parametrize("fatal",[False,True])
def test_worker_honors_stop_and_integrity_failures(tmp_path,monkeypatch,fatal):
    from types import SimpleNamespace
    import gesture.overnight as mod
    jobs=configurations()[:3]
    plan={"hours":8,"reserve_seconds":600,"configurations":jobs}
    (tmp_path/"plan.json").write_text(json.dumps(plan))
    (tmp_path/"preflight.json").write_text(json.dumps({"passed":True,"timing":{
        p:{"predicted_full_training_seconds":10}for p in ("nog","mixed")}}))
    monkeypatch.setattr(mod,"assert_frozen",lambda p:None)
    monkeypatch.setattr(mod,"require_gpu",lambda:None)
    monkeypatch.setattr(mod,"report",lambda *a:None)
    monkeypatch.setattr(mod.subprocess,"Popen",lambda *a,**k:SimpleNamespace(pid=123,terminate=lambda:None))
    calls=[]
    def run(command,**kwargs):
        calls.append(command[4])
        if fatal:
            atomic_json(tmp_path/"logs"/"baseline_bg0_train_failure.json",{"fatal_integrity":True})
            return SimpleNamespace(returncode=1)
        if command[4]=="evaluate":
            (tmp_path/"STOP").touch()
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(mod.subprocess,"run",run)
    mod.worker(tmp_path)
    state=json.loads((tmp_path/"status.json").read_text())
    if fatal:
        assert state["status"]=="stopped_on_error"and calls==["train"]
        assert state["jobs"][0]["status"]=="failed"
    else:
        assert calls==["train","evaluate"]
        assert state["jobs"][0]["status"]=="complete"
        assert all(j["status"]=="skipped"for j in state["jobs"][1:])
