"""Bounded, detached overnight ASL training queue; all jobs are explicit and logged.

Prepare after tests, then preflight on the Apple GPU, then launch::

    .venv/bin/python -m gesture.overnight prepare --out runs/overnight_asl_20261202
    .venv/bin/python -m gesture.overnight preflight --out runs/overnight_asl_20261202
    .venv/bin/python -m gesture.overnight launch --out runs/overnight_asl_20261202

Three core jobs (fresh zero-weight, NOG .3, mixed .3), then four optional jobs (.1/1).
All use conv/segments, seed 0, 30k steps. Eight-hour default queue budget, including a
45-minute reserve; measured preflight/runtime estimates gate every job. No partial-length
runs are treated as completed. No automatic optimizer-state resume is claimed. A STOP file
in the run directory requests stopping after the current job/evaluation. Local only: no
network, notifications, repository commits, test evaluation, or changes to source data.
This original pilot runner retains its archived six-case suite by default.
"""

import argparse
import csv
import dataclasses
import datetime as dt
import hashlib
import html
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from gesture.config import ASL_PILOT_STREAMS,ASL_SOURCE_SPLITS,REPO_ROOT
from gesture.data.audit import digest,json_text
from gesture.encoder.controlled import FrozenSamplerFactory
from gesture.encoder.evaluate import select_step
from gesture.encoder.models.conv import ConvSettings
from gesture.encoder.sampler import RecordingPool
from gesture.encoder.settings import EncoderSettings
from gesture.encoder.train import TrainSettings,load_checkpoint,train

DEFAULT_PROTOCOL=ASL_SOURCE_SPLITS
DEFAULT_SUITE=ASL_PILOT_STREAMS


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def atomic_json(path,value):
    temporary=path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json_text(value))
    temporary.replace(path)


def configurations():
    return [{"id":"baseline_bg0","policy":"nog","weight":0.,"core":True},
            {"id":"nog_bg0.3","policy":"nog","weight":.3,"core":True},
            {"id":"mixed_bg0.3","policy":"mixed","weight":.3,"core":True},
            {"id":"nog_bg0.1","policy":"nog","weight":.1,"core":False},
            {"id":"mixed_bg0.1","policy":"mixed","weight":.1,"core":False},
            {"id":"nog_bg1","policy":"nog","weight":1.,"core":False},
            {"id":"mixed_bg1","policy":"mixed","weight":1.,"core":False}]


def source_files():
    paths=[p for root in (REPO_ROOT/"src",REPO_ROOT/"tests",REPO_ROOT/"benchmarks")
           for p in root.rglob("*")if p.is_file() and (p.suffix in (".py",".json",".csv",".txt"))]
    paths += [REPO_ROOT/"pyproject.toml",REPO_ROOT/"uv.lock"]
    return sorted(paths)


def assert_frozen(plan):
    for relative,sha in plan["source_sha256"].items():
        if digest(REPO_ROOT/relative)!=sha:
            raise ValueError(f"source/protocol changed after preparation: {relative}")
    if digest(Path(plan["suite"])/"suite.json")!=plan["suite_sha256"]:
        raise ValueError("validation suite changed after preparation")


def prepare(out,hours=8.,steps=30000,benchmark_steps=250,protocol=DEFAULT_PROTOCOL,suite=DEFAULT_SUITE):
    if out.exists():
        raise FileExistsError(f"{out} exists; use a new directory")
    if hours<=0 or steps<1 or benchmark_steps<1:
        raise ValueError("hours and step counts must be positive")
    if shutil.disk_usage(REPO_ROOT).free<5*2**30:
        raise ValueError("less than 5 GiB free disk space")
    m=json.loads((protocol/"splits.json").read_text())
    suite_manifest=json.loads((suite/"suite.json").read_text())
    if len(suite_manifest["cases"])!=6:
        raise ValueError("expected the frozen six-case validation suite")
    settings=EncoderSettings(train_gestures=tuple(m["asl"]["gestures"]["train"]),model=ConvSettings(pooling="segments"))
    plan={"created_utc":now(),"directory":str(out.resolve()),"protocol":str(protocol.resolve()),"suite":str(suite.resolve()),
          "suite_sha256":digest(suite/"suite.json"),"hours":hours,"steps":steps,"benchmark_steps":benchmark_steps,
          "reserve_seconds":min(2700.,hours*3600*.15),"configurations":configurations(),
          "encoder_settings":dataclasses.asdict(settings),"source_sha256":{},
          "training_defaults":dataclasses.asdict(TrainSettings(steps=steps,seed=0)),
          "notes":["sequential Apple-GPU training; CPU validation-suite evaluation",
                   "fresh initialization, identical foreground episodes and ten negative windows for every job",
                   "checkpoint selection remains smoothed ASL validation 20-way classification accuracy",
                   "no optimizer-state resume; interrupted jobs remain explicitly incomplete",
                   "NOG-only uses 10 NOG; mixed uses 5 NOG + 5 other training ASL signs",
                   "preflight jobs are timing/finite-loss checks and excluded from research comparisons"]}
    out.mkdir(parents=True)
    for source in source_files():
        relative=source.relative_to(REPO_ROOT)
        destination=out/"source_snapshot"/relative
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,destination)
        plan["source_sha256"][str(relative)]=digest(source)
    atomic_json(out/"plan.json",plan)
    atomic_json(out/"status.json",{"status":"prepared","updated_utc":now(),"jobs":[]})
    return plan


def settings_for(plan):
    m=json.loads((Path(plan["protocol"])/"splits.json").read_text())
    return EncoderSettings(train_gestures=tuple(m["asl"]["gestures"]["train"]),model=ConvSettings(pooling="segments"))


def require_gpu():
    if not torch.backends.mps.is_available():
        raise RuntimeError("Apple GPU unavailable: this command needs local execution outside the sandbox")
    torch.ones(1,device="mps").sum().item()


def preflight(out):
    plan=json.loads((out/"plan.json").read_text())
    assert_frozen(plan)
    if (out/"preflight.json").exists():
        raise FileExistsError("preflight already exists")
    require_gpu()
    settings=settings_for(plan)
    pool=RecordingPool(settings)
    training=pool.training()
    protocol=Path(plan["protocol"])
    print("Verifying source membership and matched foregrounds",flush=True)
    samplers={p:FrozenSamplerFactory(protocol,p)(pool,training,settings,0)for p in ("nog","mixed")}
    traces=[]
    for i in range(64):
        a,b=samplers["nog"].sample(),samplers["mixed"].sample()
        if a.gestures!=b.gestures or a.support_sources!=b.support_sources or a.query_sources!=b.query_sources:
            raise AssertionError("foreground selections differ across policies")
        for field in ("support","query","support_mask","query_mask"):
            np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
        if i<8:
            traces.append({"gestures":a.gestures,"support_sources":a.support_sources,"query_sources":a.query_sources,
                           "mixed_negatives":samplers["mixed"].last_negatives})
    result={"passed":False,"device":"mps","torch_version":str(torch.__version__),"matched_episodes":64,
            "source_provenance":{p:s.provenance for p,s in samplers.items()},"sample_traces":traces,"timing":{}}
    del samplers,training,pool
    for policy in ("nog","mixed"):
        print(f"GPU preflight: {policy}, {plan['benchmark_steps']} steps",flush=True)
        ts=TrainSettings(steps=plan["benchmark_steps"],validate_every=plan["benchmark_steps"],seed=0,background_weight=.3)
        run=out/f"preflight_{policy}"
        started=time.monotonic()
        model=train(settings,ts,run,device=torch.device("mps"),sampler_factory=FrozenSamplerFactory(protocol,policy),
                    run_metadata={"purpose":"preflight only; not a research run"})
        elapsed=time.monotonic()-started
        restored,_=load_checkpoint(run/f"step_{ts.steps:05d}.pt")
        for a,b in zip(model.parameters(),restored.parameters()):
            torch.testing.assert_close(a.detach().cpu(),b)
        with (run/"metrics.csv").open()as f:
            rows=list(csv.DictReader(f))
        seconds=float(rows[-1]["seconds"])
        result["timing"][policy]={"wall_seconds":elapsed,"loop_seconds":seconds,
                                  "seconds_per_step":seconds/ts.steps,
                                  "predicted_full_training_seconds":max(.08,seconds/ts.steps)*plan["steps"]+max(30,elapsed-seconds)}
        del model,restored
        torch.mps.empty_cache()
    result.update(passed=True,finished_utc=now())
    atomic_json(out/"preflight.json",result)
    atomic_json(out/"status.json",{"status":"ready","updated_utc":now(),"jobs":[],"preflight_passed":True})
    print(json_text({"preflight_passed":True,"timing":result["timing"]}),flush=True)
    return result


def training_job(out,job_id):
    plan=json.loads((out/"plan.json").read_text());assert_frozen(plan);require_gpu()
    job=next(j for j in plan["configurations"]if j["id"]==job_id)
    metadata={"job":job,"plan_sha256":digest(out/"plan.json"),"source_snapshot":"see overnight source_snapshot/",
              "device":"mps","torch_version":str(torch.__version__),"seed":0}
    train(settings_for(plan),TrainSettings(steps=plan["steps"],seed=0,background_weight=job["weight"]),
          out/"training"/job_id,device=torch.device("mps"),
          sampler_factory=FrozenSamplerFactory(Path(plan["protocol"]),job["policy"]),run_metadata=metadata)


def evaluation_job(out,job_id):
    from gesture.synthetic_suite_detection import evaluate_suite
    plan=json.loads((out/"plan.json").read_text());assert_frozen(plan)
    run=out/"training"/job_id
    with (run/"metrics.csv").open()as f:
        rows=list(csv.DictReader(f))
    if int(rows[-1]["step"])!=plan["steps"]:
        raise ValueError("refusing to compare an incomplete training run")
    evaluate_suite(Path(plan["suite"]),out/"evaluation"/job_id,run,Path(plan["protocol"]),device=torch.device("cpu"))


def report(out,state):
    comparisons=[]
    for job in state["jobs"]:
        if job.get("status")!="complete":
            continue
        run=out/"training"/job["id"]
        selected,smoothed=select_step(run)
        with (run/"metrics.csv").open()as f:
            selected_row=next(r for r in csv.DictReader(f)if int(r["step"])==selected)
        summary=json.loads((out/"evaluation"/job["id"]/"summary.json").read_text())
        for policy,point in summary["encoder"].items():
            r=next(r for r in point["aggregates"]if r["group"]=="all"and r["condition"]=="pooled")
            comparisons.append({"job":job["id"],"negative_policy":job["policy"],"background_weight":job["weight"],
                                "selected_step":selected,"classification_validation_accuracy":float(selected_row["val_asl_20way_accuracy"]),
                                "smoothed_classification_accuracy":smoothed,"operating_policy":policy,
                                "threshold":point["threshold"],"recall":r["recall"],"f1":r["f1"],
                                "false_positives_per_minute":r["false_positives_per_minute"],
                                "true_positives":r["true_positives"],"false_positives":r["false_positives"],"misses":r["misses"]})
    if comparisons:
        with (out/"comparison.csv").open("w",newline="")as f:
            writer=csv.DictWriter(f,comparisons[0].keys(),lineterminator="\n");writer.writeheader();writer.writerows(comparisons)
    lines=["Overnight ASL experiment", "",f"Status: {state['status']}",f"Updated: {state['updated_utc']}",
           "One architecture (conv/segments), seed 0. New frozen background split. Ten negatives per episode.",
           "Checkpoint selection: existing smoothed ASL validation classification accuracy.",
           "Detection thresholds fit on the six-case validation suite; these are development results, not final test performance.",
           "Paired and cross-case source reuse is recorded in the frozen suite; no confidence intervals are claimed.",""]
    for job in state["jobs"]:
        lines.append(f"{job['id']}: {job['status']}"+(f" ({job['detail']})"if job.get("detail")else""))
    if comparisons:
        lines += ["","Completed model comparisons"]
        for r in comparisons:
            lines.append(f"  {r['job']}/{r['operating_policy']}: ASL classification {r['classification_validation_accuracy']:.1%}; "
                         f"detection recall {r['recall']:.1%}; {r['false_positives_per_minute']:.3f} FP/min; F1 {r['f1']:.3f}")
    lines += ["","Logs: runner.log, logs/<job>_train.log, logs/<job>_evaluate.log.",
              "Progress: status.json and training/<job>/progress.json. Checkpoints saved every 500 steps.",
              "Create a file named STOP in this directory to stop after the current job/evaluation.",
              "Interrupted jobs are incomplete and are not automatically resumed. Existing outputs are never overwritten."]
    temporary=out/"report.tmp";temporary.write_text("\n".join(lines)+"\n");temporary.replace(out/"report.txt")
    body="".join(f"<tr><td>{html.escape(r['job'])}</td><td>{html.escape(r['operating_policy'])}</td><td>{r['classification_validation_accuracy']:.1%}</td>"
                 f"<td>{r['recall']:.1%}</td><td>{r['false_positives_per_minute']:.3f}</td><td>{r['f1']:.3f}</td>"
                 f"<td><a href='evaluation/{r['job']}/index.html'>Details</a></td></tr>"for r in comparisons)
    page="<!doctype html><html lang='en'><meta charset='utf-8'><title>Overnight ASL experiment</title><style>body{font:16px/1.5 system-ui;max-width:1200px;margin:30px auto;padding:0 20px}td,th{padding:9px;border-bottom:1px solid #aaa;text-align:left}table{border-collapse:collapse}</style>"
    page+=f"<h1>Overnight ASL experiment</h1><p>Status: {html.escape(state['status'])} · {html.escape(state['updated_utc'])}</p>"
    page+="<p>Validation results; shared source footage and thresholds fitted on this suite. <a href='report.txt'>Full report and job status</a></p>"
    page+="<table><tr><th>Run</th><th>Operating rule</th><th>Classification</th><th>Detection recall</th><th>FP/min</th><th>F1</th><th>Inspect</th></tr>"+body+"</table>"
    if comparisons:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig,ax=plt.subplots(figsize=(10,5),layout="constrained")
            for job in state["jobs"]:
                p=out/"training"/job["id"]/"metrics.csv"
                if p.exists():
                    with p.open()as f:r=list(csv.DictReader(f))
                    ax.plot([int(x["step"])for x in r],[float(x["val_asl_20way_accuracy"])for x in r],label=job["id"])
            ax.set(xlabel="Optimizer step",ylabel="ASL validation 20-way accuracy",title="Training and checkpoint-selection curves")
            ax.legend(fontsize=8);ax.grid(alpha=.2)
            fig.savefig(out/"training_curves.png",dpi=140);plt.close(fig)
            page+="<p><img style='max-width:100%' src='training_curves.png' alt='Classification training curves'></p>"
        except ImportError:
            pass
    temporary=out/"report_html.tmp";temporary.write_text(page+"</html>");temporary.replace(out/"report.html")


def fits(remaining,predicted_training,predicted_evaluation,reserve):
    return remaining>=predicted_training*1.15+predicted_evaluation+reserve


def worker(out):
    plan=json.loads((out/"plan.json").read_text());assert_frozen(plan);require_gpu()
    pre=json.loads((out/"preflight.json").read_text())
    if not pre["passed"]:
        raise ValueError("preflight did not pass")
    fd=os.open(out/"worker.lock",os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    with os.fdopen(fd,"w")as f:f.write(str(os.getpid()))
    started=time.time()
    state={"status":"running","pid":os.getpid(),"started_utc":now(),"updated_utc":now(),
           "deadline_unix":started+plan["hours"]*3600,"jobs":[],"stage":"starting"}
    (out/"logs").mkdir()
    awake=subprocess.Popen(["/usr/bin/caffeinate","-i","-w",str(os.getpid())],stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    state["keep_awake_pid"]=awake.pid
    measured_train={};measured_eval=[]
    def update():
        state["updated_utc"]=now();atomic_json(out/"status.json",state);report(out,state)
    try:
        update()
        for spec in plan["configurations"]:
            assert_frozen(plan)
            remaining=state["deadline_unix"]-time.time()
            predicted=measured_train.get(spec["policy"],pre["timing"][spec["policy"]]["predicted_full_training_seconds"])
            evaluation=max([600.]+measured_eval)
            if (out/"STOP").exists() or not fits(remaining,predicted,evaluation,plan["reserve_seconds"]):
                reason="STOP requested"if (out/"STOP").exists()else"insufficient measured time budget"
                state["jobs"].append({**spec,"status":"skipped","detail":reason});update();continue
            job={**spec,"status":"running","started_utc":now()};state["jobs"].append(job)
            for stage in ("train","evaluate"):
                state["stage"]=f"{spec['id']}/{stage}";update()
                stage_start=time.time()
                log=out/"logs"/f"{spec['id']}_{stage}.log"
                print(f"{now()} START {state['stage']}",flush=True)
                with log.open("xb")as f:
                    result=subprocess.run([sys.executable,"-u","-m","gesture.overnight",stage,"--out",str(out),"--job",spec["id"]],
                                          cwd=REPO_ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
                duration=time.time()-stage_start
                job[stage+"_seconds"]=duration
                if result.returncode:
                    job.update(status="failed",detail=f"{stage} failed with code {result.returncode}; see {log.name}")
                    update()
                    failure=out/"logs"/f"{spec['id']}_{stage}_failure.json"
                    if failure.exists() and json.loads(failure.read_text()).get("fatal_integrity"):
                        raise ValueError("input/configuration integrity failure; stopping queue")
                    break
                if stage=="train":measured_train[spec["policy"]]=duration
                else:measured_eval.append(duration)
                print(f"{now()} DONE {state['stage']} ({duration:.1f}s)",flush=True)
            else:
                job.update(status="complete",finished_utc=now())
            update()
        state.update(status="complete"if all(j["status"]=="complete"for j in state["jobs"])else"finished_with_skips_or_failures",stage="finished")
    except BaseException as exc:
        state.update(status="stopped_on_error",error=f"{type(exc).__name__}: {exc}",stage="stopped")
        for job in state["jobs"]:
            if job["status"]=="running":job.update(status="incomplete",detail=state["error"])
        traceback.print_exc()
    finally:
        update()
        awake.terminate()


def launch(out):
    plan=json.loads((out/"plan.json").read_text());assert_frozen(plan)
    if not json.loads((out/"preflight.json").read_text())["passed"]:
        raise ValueError("preflight must pass before launch")
    if (out/"worker.lock").exists() or (out/"launch.json").exists():
        raise FileExistsError("queue already launched; no duplicate or automatic resume")
    env=dict(os.environ,PYTHONUNBUFFERED="1",MPLCONFIGDIR=str(out/"cache"/"matplotlib"),XDG_CACHE_HOME=str(out/"cache"))
    with (out/"runner.log").open("xb")as log:
        process=subprocess.Popen([sys.executable,"-u","-m","gesture.overnight","worker","--out",str(out)],
                                 cwd=REPO_ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                                 start_new_session=True,env=env)
    value={"pid":process.pid,"launched_utc":now(),"directory":str(out),"log":str(out/"runner.log")}
    atomic_json(out/"launch.json",value)
    print(json_text(value),flush=True)
    return value


def main():
    parser=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action",choices=("prepare","preflight","launch","worker","train","evaluate","status"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--hours",type=float,default=8.)
    parser.add_argument("--steps",type=int,default=30000)
    parser.add_argument("--benchmark-steps",type=int,default=250)
    parser.add_argument("--job")
    args=parser.parse_args();out=args.out.resolve()
    try:
        if args.action=="prepare":prepare(out,args.hours,args.steps,args.benchmark_steps)
        elif args.action=="preflight":preflight(out)
        elif args.action=="launch":launch(out)
        elif args.action=="worker":worker(out)
        elif args.action=="train":training_job(out,args.job)
        elif args.action=="evaluate":evaluation_job(out,args.job)
        else:print((out/"status.json").read_text())
    except BaseException as exc:
        if args.action in ("train","evaluate") and (out/"logs").exists():
            atomic_json(out/"logs"/f"{args.job}_{args.action}_failure.json",{
                "type":type(exc).__name__,"message":str(exc),"fatal_integrity":isinstance(exc,(ValueError,AssertionError))})
        raise


if __name__=="__main__":
    main()
