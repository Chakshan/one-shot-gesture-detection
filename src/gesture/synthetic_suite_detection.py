"""Evaluate DTW and an existing encoder over a fixed paired ASL validation suite.

    .venv/bin/python -m gesture.synthetic_suite_detection \
      --suite runs/asl_detection/validation/streams \
      --out runs/asl_detection/validation/evaluations/new_model

One threshold per method is fitted across ALL vocabularies/cases/conditions. Results are
validation diagnostics, not an unbiased test estimate. All source reuse is preserved in
the report; no independence assumptions or confidence intervals. Frozen matching rules,
no training, no test sources. Exact sweeps can take a few minutes on CPU. Cache reuse:
pass --scores-from <previous output> and a NEW --out to change budgets without inference.
Use --dtw-from <previous output> when evaluating another checkpoint on the identical suite
to reuse the verified, checkpoint-independent DTW scores. Encoder inference still runs.
"""

import argparse
import dataclasses
import html
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from gesture.config import ASL_DIR,ASL_SOURCE_SPLITS,IPN_DIR
from gesture.data.audit import digest,json_text
from gesture.data.synthetic_metadata import case_metadata_paths
from gesture.dtw import DTWDetector,DTWSettings
from gesture.encoder.detector import EncoderDetector
from gesture.encoder.evaluate import checkpoint_path,select_step,write_csv
from gesture.encoder.train import RUNS_DIR,git_state,load_checkpoint
from gesture.evaluation import EvalSettings,evaluate
from gesture.synthetic_detection import (event_details,evaluate_pooled,exposure_rows,load_example,load_scores,
                                         metrics,save_scores,score_pair,scoring_code,select_operating_points,threshold_sweep)


def read_suite(suite,protocol,data_dirs):
    m=json.loads((suite/"suite.json").read_text())
    if m["schema_version"]!=1 or m["conditions"]!=["control","mixed"]:
        raise ValueError("unsupported suite schema or conditions")
    for name,sha in m["protocol_sha256"].items():
        if digest(protocol/name)!=sha:
            raise ValueError("suite and frozen protocol differ")
    order=m.get("case_order",list(m["cases"]))
    if not order or len(set(order))!=len(order) or set(order)!=set(m["cases"]):
        raise ValueError("suite case order does not cover every case exactly once")
    cases={}
    for case_id in order:
        spec=m["cases"][case_id]
        path=suite/spec["path"]
        if "/"in case_id or not path.resolve().is_relative_to(suite.resolve()):
            raise ValueError("invalid case identity or path")
        manifest_path, _ = case_metadata_paths(path)
        manifest_sha256 = spec.get("case_manifest_sha256", spec.get("example_sha256"))
        if digest(manifest_path)!=manifest_sha256:
            raise ValueError(f"{case_id}: example differs from frozen suite")
        example,recs,timeline,demos=load_example(path,protocol,data_dirs)
        if (example["split"]!="val" or len(demos)!=spec["ways"] or example["vocabulary"]!=spec["vocabulary"]
                or example["demo_subject"]!=spec["demo_subject"] or example["stream_asl_subject"]!=spec["stream_subject"]
                or example["settings"]["seconds"]!=spec["seconds_per_condition"]):
            raise ValueError(f"{case_id}: case specification disagrees with its example")
        cases[case_id]={"manifest":example,"recordings":recs,"timeline":timeline,"demos":demos,"spec":spec}
    return m,cases


def suite_aggregates(method,policy,tau,streams,cases):
    rows=[]
    for ways in (None,5,10):
        selected=[s for s in streams if ways is None or cases[s.video.split("/")[0]]["spec"]["ways"]==ways]
        for condition in ("pooled","control","mixed"):
            subset=[s for s in selected if condition=="pooled" or s.video.endswith("/"+condition)]
            if subset:
                rows.append({"method":method,"policy":policy,"group":"all"if ways is None else f"{ways}way",
                             "condition":condition,"threshold":tau,**metrics(evaluate_pooled(subset,tau))})
    return rows


def evaluate_suite(suite,out,run=RUNS_DIR/"asl_s0",protocol=ASL_SOURCE_SPLITS,
                   data_dirs=None,step=None,device=torch.device("cpu"),budgets=(.1,.5,1.),scores_from=None,dtw_from=None):
    if out.exists():
        raise FileExistsError(f"{out} exists; choose a new output directory")
    if scores_from is not None and dtw_from is not None:
        raise ValueError("choose full cached scores or a shared DTW baseline, not both")
    dirs=data_dirs or {"asl":ASL_DIR,"ipn":IPN_DIR}
    manifest,cases=read_suite(suite,protocol,dirs)
    checkpoint=checkpoint_path(run,step)
    model,settings=load_checkpoint(checkpoint,device)
    val_signs=json.loads((protocol/"splits.json").read_text())["asl"]["gestures"]["val"]
    if settings.asl_split!="signers" or set(settings.train_gestures)&set(val_signs):
        raise ValueError("checkpoint must use the signer split and hold out all validation signs")
    if settings.asl_trim is not None or not settings.featurizer.uses_seconds:
        raise ValueError("this first suite requires an untrimmed window-based encoder")
    if any(settings.max_window_s>c["manifest"]["settings"]["replacement_margin_s"]for c in cases.values()):
        raise ValueError("encoder window exceeds paired replacement margin")
    expected_settings={case_id:EvalSettings(gestures=tuple(c["demos"]))for case_id,c in cases.items()}
    key={"suite_sha256":digest(suite/"suite.json"),"checkpoint_sha256":digest(checkpoint),
         "case_manifest_hashes":{case_id:digest(case_metadata_paths(suite/c["spec"]["path"])[0])for case_id,c in cases.items()},
         "stream_annotation_hashes":{case_id:digest(case_metadata_paths(suite/c["spec"]["path"])[1])for case_id,c in cases.items()},
         "evaluation_settings":{case_id:dataclasses.asdict(s)for case_id,s in expected_settings.items()},
         "scoring_code_sha256":scoring_code(),"suite_scoring_code_sha256":digest(Path(__file__)),"device":str(device)}
    key=json.loads(json.dumps(key))
    scores={"dtw":[],"encoder":[]}
    if scores_from is None:
        detectors={"dtw":DTWDetector(),"encoder":EncoderDetector(model,settings,device)}
        if dtw_from is not None:
            prior=json.loads((dtw_from/"config.json").read_text())
            # DTW is independent of encoder weights; every other input and rule must match.
            context=lambda k:{name:value for name,value in k.items() if name!="checkpoint_sha256"}
            dtw_settings=json.loads(json.dumps(dataclasses.asdict(DTWSettings())))
            if context(prior["cache_key"])!=context(key) or prior["dtw_settings"]!=dtw_settings:
                raise ValueError("shared DTW scores differ in suite, settings, scoring code or device")
            path=dtw_from/"scores_dtw.npz"
            if digest(path)!=prior["score_sha256"]["dtw"]:
                raise ValueError("shared DTW score archive differs from its recorded hash")
            scores["dtw"]=load_scores(path)
            del detectors["dtw"]
            print(f"Reusing verified DTW scores: {dtw_from}",flush=True)
        for method,detector in detectors.items():
            for case_id,case in cases.items():
                print(f"Scoring {method}: {case_id}",flush=True)
                for s in score_pair(detector,case["recordings"],case["demos"],expected_settings[case_id]):
                    scores[method].append(dataclasses.replace(s,video=f"{case_id}/{s.video}",demo_video=f"{case_id}/demos"))
    else:
        prior=json.loads((scores_from/"config.json").read_text())
        if prior["cache_key"]!=key:
            raise ValueError("cached suite scores differ in source, checkpoint, rules, code or device")
        for method in scores:
            path=scores_from/f"scores_{method}.npz"
            if digest(path)!=prior["score_sha256"][method]:
                raise ValueError("cached suite score file differs from its recorded hash")
            scores[method]=load_scores(path)
    expected=[f"{case_id}/{condition}"for case_id in cases for condition in ("control","mixed")]
    for streams in scores.values():
        if [s.video for s in streams]!=expected or any(s.settings!=expected_settings[s.video.split("/")[0]]for s in streams):
            raise ValueError("cached suite score identities or settings disagree")
    config={"purpose":"validation suite diagnostics; thresholds fitted and reported on the same suite",
            "cache_key":key,"git":git_state(),"suite":str(suite),"checkpoint":str(checkpoint),
            "checkpoint_step":int(checkpoint.stem.split("_")[1]),
            "checkpoint_selection":"given"if step is not None else "existing smoothed ASL validation classification rule",
            "checkpoint_selection_smoothed_accuracy":select_step(run)[1]if step is None else None,
            "encoder_settings":dataclasses.asdict(settings),"dtw_settings":dataclasses.asdict(DTWSettings()),
            "budget_values":list(budgets),"calibration":"none","source_usage":manifest["source_usage"],
            "threshold_rule":"one threshold per method across all cases, vocabulary sizes and conditions; exact nearest-score boundaries",
            "budget_rule":"maximize pooled recall within pooled FP/total-minute budget; ties fewer FP then lower threshold",
            "near_join_window_s":.5,"scores_from":str(scores_from)if scores_from else None,
            "dtw_from":str(dtw_from)if dtw_from else None,
            "execution":{"torch_version":str(torch.__version__),"torch_num_threads":torch.get_num_threads()},
            "limitations":["validation thresholds are fitted on the suite being described; this is not held-out performance",
                           "paired conditions share target performances and most background; cross-case reuse is measured",
                           "no confidence intervals or independent-exposure assumptions",
                           "0.5s grace can count a previous gesture while the next is underway; those hits remain flagged",
                           "near-join flags overlap activity labels and do not establish the cause of errors",
                           "methods retain existing different window rules: DTW demo duration, encoder saved headroom",
                           f"{len(cases)} cases with fixed vocabularies/arrangements; participant and source coverage are constrained by the validation pool"]}
    sweeps,points,summary={},{},{}
    per_case,aggregates,events,misses,exposure=[],[],[],[],[]
    for method,streams in scores.items():
        print(f"Selecting a shared {method} threshold across {len(streams)} streams",flush=True)
        sweeps[method]=threshold_sweep(streams,progress=lambda s:print(f"  {method}: {s}",flush=True))
        points[method]=select_operating_points(sweeps[method],budgets)
        summary[method]={}
        for policy,tau in points[method].items():
            rows=suite_aggregates(method,policy,tau,streams,cases)
            aggregates.extend(rows)
            summary[method][policy]={"threshold":tau,"aggregates":rows,"cases":{}}
            for stream in streams:
                case_id,condition=stream.video.split("/")
                case=cases[case_id]
                context={"method":method,"policy":policy,"case":case_id,"ways":case["spec"]["ways"]}
                r=metrics(evaluate([stream],tau))
                per_case.append({**context,"condition":condition,"threshold":tau,**r})
                summary[method][policy]["cases"].setdefault(case_id,{})[condition]=r
                ev,mi=event_details(stream,tau,case["timeline"][condition],case["manifest"]["streams"][condition])
                events.extend({**context,**row,"condition":condition}for row in ev)
                misses.extend({**context,**row,"condition":condition}for row in mi)
                exposure.extend({**context,**row,"condition":condition}for row in
                                exposure_rows(stream,case["timeline"][condition],case["manifest"]["streams"][condition],ev))
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".suite-detection-",dir=out.parent)as temporary:
        stage=Path(temporary)
        config["score_sha256"]={}
        for method,streams in scores.items():
            path=stage/f"scores_{method}.npz"
            save_scores(path,streams)
            restored=load_scores(path)
            for a,b in zip(streams,restored):
                np.testing.assert_array_equal(a.distances,b.distances)
            for tau in points[method].values():
                if metrics(evaluate_pooled(streams,tau))!=metrics(evaluate_pooled(restored,tau)):
                    raise AssertionError("suite score reload changed pooled results")
            config["score_sha256"][method]=digest(path)
            write_csv(stage/f"threshold_sweep_{method}.csv",sweeps[method],list(sweeps[method][0]))
        (stage/"config.json").write_text(json_text(config))
        (stage/"summary.json").write_text(json_text(summary))
        write_csv(stage/"operating_points.csv",per_case,list(per_case[0]))
        write_csv(stage/"aggregates.csv",aggregates,list(aggregates[0]))
        common=("method","policy","case","ways","condition")
        for name,rows,fields in (
            ("events.csv",events,common+("frame","seconds","predicted","outcome","reason","matched_instance","timing_s","actual_activity","actual_label","tp_during_other_target","near_join","nearest_join_s")),
            ("misses.csv",misses,common+("gesture","instance","start","end","eligible_scoring_steps_with_grace","reason")),
            ("exposure.csv",exposure,common+("activity","seconds","false_positives","fp_per_activity_minute"))):
            write_csv(stage/name,rows,fields)
        write_report(stage,config,manifest,summary,events,per_case)
        try:
            from gesture.synthetic_detection_plot import plot_diagnostics
            for case_id,case in cases.items():
                case_out=stage/"cases"/case_id
                case_out.mkdir(parents=True)
                local={method:[dataclasses.replace(s,video=s.video.split("/")[1])for s in streams if s.video.startswith(case_id+"/")]
                       for method,streams in scores.items()}
                plot_diagnostics(case_out,local,points,case["timeline"],case["manifest"],
                                 [e for e in events if e["case"]==case_id],
                                 title=f"{case_id} · shared thresholds fitted across the complete validation suite")
            plot_comparison(stage,per_case,cases)
        except ImportError:
            with (stage/"report.txt").open("a")as f:
                f.write("\nPlots omitted: install project development dependencies for Matplotlib.\n")
        if out.exists():
            raise FileExistsError(out)
        stage.rename(out)
    return summary


def write_report(out,config,manifest,summary,events,per_case):
    lines=["Synthetic ASL validation suite: detection diagnostics","",config["purpose"],
           f"Checkpoint: {config['checkpoint']}",f"One threshold per method across all {len(manifest['cases'])} cases and both conditions.",
           "Frozen rules: 15Hz scoring, 70% demo presence, 50% recent hand presence, 3-step persistence, 0.5s grace.",
           "The 0.2s persistence setting spans 0.133s from first positive to third positive. No score calibration.",""]
    for method,policies in summary.items():
        lines.append(method.upper())
        for policy,selected in policies.items():
            lines.append(f"  {policy}: shared threshold {selected['threshold']:.9g}")
            for r in selected["aggregates"]:
                lines.append(f"    {r['group']}/{r['condition']}: {r['true_positives']} TP, {r['false_positives']} FP, "
                             f"{r['misses']} misses; recall {r['recall']:.1%}; F1 {r['f1']:.3f}; "
                             f"{r['false_positives_per_minute']:.3f} FP/min over {r['minutes']:g} evaluated min")
            ev=[e for e in events if e["method"]==method and e["policy"]==policy]
            fps=[e for e in ev if e["outcome"]=="fp"]
            tps=[e for e in ev if e["outcome"]=="tp"]
            lines += [f"    FP activity: {dict(Counter(e['actual_activity']for e in fps))}; reasons: {dict(Counter(e['reason']for e in fps))}",
                      f"    FP within +/-0.5s of a join: {sum(e['near_join']for e in fps)}/{len(fps)} (overlapping flag)",
                      f"    TP after last annotated frame: {sum(e['timing_s']>0 for e in tps)}/{len(tps)}; "
                      f"TP during another target: {sum(e['tp_during_other_target']for e in tps)}/{len(tps)}"]
        lines.append("")
    lines.append("Per-case results at the shared maximum-F1 thresholds")
    for r in per_case:
        if r["policy"]=="max_f1":
            lines.append(f"  {r['method']}/{r['case']}/{r['condition']}: {r['true_positives']} TP, {r['false_positives']} FP, {r['misses']} misses; {r['false_positives_per_minute']:.2f} FP/min")
    lines += ["","Source usage"]
    for d in ("asl","ipn"):
        u=manifest["source_usage"][d]
        lines.append(f"  {d}: {u['unique_recordings']} unique recordings; {u['unique_source_minutes']:.2f} unique min; "
                     f"{u['source_minutes_used_in_multiple_cases']:.2f} source min appear in multiple cases.")
    lines += ["",manifest["source_usage"]["counting_note"],"","Limitations",*["  "+s for s in config["limitations"]],
              "","Files: config.json / summary.json; operating_points.csv (each case); aggregates.csv (5way/10way/all);",
              "events.csv (every trigger, late/overlapping hits and FP attribution); misses.csv; exposure.csv;",
              "scores_*.npz (reusable distances); threshold_sweep_*.csv; comparison.png; cases/<case>/diagnostics.png."]
    (out/"report.txt").write_text("\n".join(lines)+"\n")
    table="".join(f"<tr><td>{html.escape(r['method'])}</td><td>{html.escape(r['case'])}</td><td>{r['condition']}</td>"
                  f"<td>{r['true_positives']}</td><td>{r['false_positives']}</td><td>{r['recall']:.0%}</td><td>{r['false_positives_per_minute']:.2f}</td>"
                  f"<td><a href='cases/{r['case']}/diagnostics.png'>Scores</a></td></tr>"for r in per_case if r["policy"]=="max_f1")
    (out/"index.html").write_text("<!doctype html><html lang='en'><meta charset='utf-8'><title>ASL validation results</title>"
        "<style>body{max-width:1200px;margin:30px auto;padding:0 20px;font:16px/1.5 system-ui;background:#10151e;color:#ecf2fc}"
        "table{width:100%;border-collapse:collapse}td,th{padding:9px;text-align:left;border-bottom:1px solid #44546b}a{color:#64dbcd}img{width:100%}</style>"
        "<h1>ASL validation suite results</h1><p>Shared maximum-F1 thresholds fitted across this validation suite. Source footage is reused; these are development results.</p>"
        "<p><a href='report.txt'>Full report, budgets and reuse</a> · <a href='events.csv'>Detection events</a></p><img src='comparison.png' alt='Per-case recall and false positives'>"
        "<table><tr><th>Method</th><th>Case</th><th>Condition</th><th>TP</th><th>FP</th><th>Recall</th><th>FP/min</th><th>Inspect</th></tr>"+table+"</table></html>")


def plot_comparison(out,rows,cases):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    selected=[r for r in rows if r["policy"]=="max_f1"]
    fig,axes=plt.subplots(2,1,figsize=(12,7),sharex=True,layout="constrained")
    keys=list(cases)
    groups=[("dtw","control"),("dtw","mixed"),("encoder","control"),("encoder","mixed")]
    for i,(method,condition)in enumerate(groups):
        subset={r["case"]:r for r in selected if r["method"]==method and r["condition"]==condition}
        x=np.arange(len(keys))+(i-1.5)*.19
        for ax,field in zip(axes,("recall","false_positives_per_minute")):
            ax.bar(x,[subset[k][field]for k in keys],width=.18,label=f"{method} / {condition}",
                   color="#5d87b0"if method=="dtw"else"#42a28b",hatch="//"if condition=="mixed"else None,alpha=.85)
            ax.grid(axis="y",alpha=.2)
    axes[0].set(ylabel="Target recall",ylim=(0,1.05))
    axes[1].set(ylabel="False positives / evaluated minute",xticks=np.arange(len(keys)),xticklabels=keys)
    axes[1].tick_params(axis="x",labelrotation=60,labelsize=8)
    axes[0].legend(ncol=2)
    fig.suptitle(f"{len(cases)} paired validation cases · one fitted threshold per method across the suite\n"
                 "Threshold selection uses these same cases. Source reuse prevents treating all generated footage as independent.")
    fig.savefig(out/"comparison.png",dpi=140)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--suite",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--run",default="asl_s0")
    parser.add_argument("--step",type=int)
    parser.add_argument("--source-splits","--protocol",dest="protocol",type=Path,default=ASL_SOURCE_SPLITS,
                        help="frozen source assignments and audit directory")
    parser.add_argument("--data-dir",type=Path)
    parser.add_argument("--device",choices=("cpu","mps"),default="cpu")
    parser.add_argument("--fp-budgets",type=float,nargs="+",default=[.1,.5,1.])
    parser.add_argument("--scores-from",type=Path)
    parser.add_argument("--dtw-from",type=Path,help="reuse a verified checkpoint-independent DTW baseline")
    args=parser.parse_args()
    dirs={d:args.data_dir/d for d in ("asl","ipn")}if args.data_dir else None
    try:
        evaluate_suite(args.suite,args.out,RUNS_DIR/args.run,args.protocol,dirs,args.step,torch.device(args.device),tuple(args.fp_budgets),args.scores_from,args.dtw_from)
    except (OSError,ValueError,KeyError)as exc:
        parser.exit(1,f"suite evaluation failed: {exc}\n")
    print(f"Saved {args.out}/index.html")


if __name__=="__main__":
    main()
