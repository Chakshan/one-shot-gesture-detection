"""Freeze six paired validation cases: three signer pairs x five/ten registered signs.

    .venv/bin/python -m gesture.data.synthetic_suite --out runs/asl_synthetic_v1/suite_s0

Each case has a control/mixed pair and its own original cross-person demonstrations.
5-way: 60s, five unique target events, two unregistered signs. 10-way: 120s, ten target
events, four unregistered signs. Source-frame reuse is forbidden within each stream and
explicitly measured across cases. Selection uses source eligibility, never model scores.
No training/test sources, inference, interpolation, or tracking-quality filtering of
ASL stream performances. Generated outputs are immutable; use a new directory to repeat.
"""

import argparse
import csv
import html
import itertools
import json
import tempfile
from collections import defaultdict
from pathlib import Path

from gesture.config import ASL_DIR,FPS,IPN_DIR,REPO_ROOT
from gesture.data.audit import digest,json_text
from gesture.data.synthetic import ExampleSettings,Sources,write_example
from gesture.data.synthetic_metadata import CASE_MANIFEST


def choose_pairs(instances,count=3):
    streams,supports=defaultdict(set),defaultdict(set)
    for r in instances:
        streams[r["subject"]].add(r["label"])
        if r["support_eligible"]:
            supports[r["subject"]].add(r["label"])
    eligible=[{"demo_subject":a,"stream_subject":b,"common_signs":len(supports[a]&streams[b])}
              for a in sorted(supports) for b in sorted(streams)
              if a!=b and len(streams[b])>=14 and len(supports[a]&streams[b])>=10]
    if not isinstance(count,int) or count<1 or len(eligible)<count:
        raise ValueError("not enough signer pairs for 10 targets and four distinct distractors")
    def rank(group):
        demos={r["demo_subject"]for r in group}
        queries={r["stream_subject"]for r in group}
        return len(demos|queries),len(queries),len(demos),sum(r["common_signs"]for r in group)
    # eligible is sorted; max keeps the earliest lexicographic combination on objective ties.
    chosen=max(itertools.combinations(eligible,count),key=rank)
    return sorted(chosen,key=lambda r:(-r["common_signs"],r["demo_subject"],r["stream_subject"]))


def merge_ranges(ranges):
    out=[]
    for a,b in sorted(ranges):
        if out and a<=out[-1][1]:
            out[-1][1]=max(out[-1][1],b)
        else:
            out.append([a,b])
    return out


def source_usage(cases,sources):
    """Count cross-case reuse AFTER collapsing the intentional within-pair sharing."""
    uses=defaultdict(lambda:defaultdict(list))
    exposures=defaultdict(int)
    roles=defaultdict(set)
    for case_id,m in cases.items():
        for condition,parts in m["streams"].items():
            for p in parts:
                key=p["dataset"],p["video"]
                uses[key][case_id].append([p["source_start"],p["source_end"]])
                exposures[key]+=p["source_end"]-p["source_start"]
                roles[key].add("stream_"+p["kind"])
        for demo in m["demonstrations"]:
            key="asl",demo["video"]
            # Saved demos include the original clip's context. Count it once per case,
            # not once for each paired stream or once for each evaluated method.
            n=sources.get("asl",demo["video"]).num_frames
            uses[key][case_id].append([0,n])
            exposures[key]+=n
            roles[key].add("demonstration")
    rows=[]
    for (dataset,video),by_case in sorted(uses.items()):
        changes=defaultdict(int)
        case_frames=0
        for ranges in by_case.values():
            for a,b in merge_ranges(ranges):
                case_frames+=b-a
                changes[a]+=1
                changes[b]-=1
        depth,previous,unique,multiple=0,None,0,0
        for frame,delta in sorted(changes.items()):
            if previous is not None:
                unique+=(frame-previous)*(depth>0)
                multiple+=(frame-previous)*(depth>1)
            depth+=delta
            previous=frame
        row=sources.rows[dataset,video]
        rows.append({"dataset":dataset,"video":video,"subject":row["subject"],"sha256":row["sha256"],
                     "roles":";".join(sorted(roles[dataset,video])),"case_count":len(by_case),
                     "cases":";".join(sorted(by_case)),"exposed_frames_including_pair_sharing":exposures[dataset,video],
                     "case_union_frames":case_frames,"unique_source_frames":unique,
                     "source_frames_in_multiple_cases":multiple,"extra_frame_uses_across_cases":case_frames-unique})
    summary={d:{"unique_recordings":sum(r["dataset"]==d for r in rows),
                "unique_source_minutes":sum(r["unique_source_frames"]for r in rows if r["dataset"]==d)/FPS/60,
                "source_minutes_used_in_multiple_cases":sum(r["source_frames_in_multiple_cases"]for r in rows if r["dataset"]==d)/FPS/60,
                "extra_frame_use_minutes_across_cases":sum(r["extra_frame_uses_across_cases"]for r in rows if r["dataset"]==d)/FPS/60}
             for d in ("asl","ipn")}
    summary["counting_note"]="Per-case unions collapse control/mixed sharing. Demonstration clips count once per case, including saved context."
    return rows,summary


def generate_suite(out,protocol=REPO_ROOT/"protocols/asl_synthetic_v1",data_dirs=None,seed=0,pair_count=3):
    if out.exists():
        raise FileExistsError(f"{out} exists; choose a new output directory")
    sources=Sources(protocol,data_dirs or {"asl":ASL_DIR,"ipn":IPN_DIR})
    pairs=choose_pairs(sources.asl_instances(),pair_count)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".suite-",dir=out.parent)as temporary:
        stage=Path(temporary)
        specs,examples={},{}
        for i,pair in enumerate(pairs):
            for j,ways in enumerate((5,10)):
                case_id=f"pair_{i+1}_{ways}way"
                relative=f"cases/{case_id}"
                settings=ExampleSettings(seed=seed+2*i+j,seconds=12.*ways,ways=ways,distractor_events=ways*2//5,
                                         demo_subject=pair["demo_subject"],stream_subject=pair["stream_subject"])
                print(f"Generating {case_id}: {pair['demo_subject']} -> {pair['stream_subject']}",flush=True)
                m=write_example(sources,settings,stage/relative)
                examples[case_id]=m
                specs[case_id]={"path":relative,"case_manifest_sha256":digest(stage/relative/CASE_MANIFEST),
                                "ways":ways,"seconds_per_condition":settings.seconds,"seed":settings.seed,
                                "demo_subject":pair["demo_subject"],"stream_subject":pair["stream_subject"],
                                "vocabulary":m["vocabulary"],"distractor_events":settings.distractor_events}
        rows,usage=source_usage(examples,sources)
        manifest={"schema_version":1,"purpose":"small fixed validation suite; no held-out performance claims",
                  "seed":seed,"pairs":pairs,"cases":specs,"case_order":list(specs),"conditions":["control","mixed"],
                  "protocol_sha256":{n:digest(protocol/n)for n in ("splits.json","recordings.csv")},
                  "code_sha256":digest(Path(__file__)),"source_usage":usage,
                  "pair_selection_rule":"maximize participant coverage, then distinct stream people, distinct demo people, common signs; lexicographic ties",
                  "rules":{"seconds_per_target":12,"distractors_per_minute":2,"adjacent_gap_s":.3,
                           "background_crop_min_presence":.5,"stream_tracking_filter":"none",
                           "background_reuse":"forbidden within a stream; measured across cases"}}
        (stage/"suite.json").write_text(json_text(manifest))
        with (stage/"source_usage.csv").open("w",newline="")as f:
            writer=csv.DictWriter(f,rows[0].keys(),lineterminator="\n")
            writer.writeheader();writer.writerows(rows)
        write_suite_report(stage,manifest)
        if out.exists():
            raise FileExistsError(out)
        stage.rename(out)
    return manifest


def write_suite_report(out,m):
    total=sum(c["seconds_per_condition"]for c in m["cases"].values())/60
    lines=["Synthetic ASL validation suite","",f"Cases: {len(m['cases'])}; generated streams: {2*len(m['cases'])}",
           f"Duration: {total:.1f} minutes per condition; {2*total:.1f} evaluated minutes including paired sharing.",
           "No training/test sources. All assigned stream performances retain original tracking gaps.",
           "One 0.3s adjacent-target gap per case; other targets are sparse. No model scores used for selection.",""]
    for case_id,c in m["cases"].items():
        lines.append(f"{case_id}: {c['demo_subject']} -> {c['stream_subject']}; {c['ways']} signs; "
                     f"{c['seconds_per_condition']:g}s per condition; {c['distractor_events']} distractors in mixed; seed {c['seed']}.")
    lines += ["","Unique source usage (includes saved demonstrations; paired footage collapsed)"]
    for dataset in ("asl","ipn"):
        u=m["source_usage"][dataset]
        lines.append(f"  {dataset}: {u['unique_recordings']} source recordings; {u['unique_source_minutes']:.2f} unique min; "
                     f"{u['source_minutes_used_in_multiple_cases']:.2f} source min appear in multiple cases; "
                     f"{u['extra_frame_use_minutes_across_cases']:.2f} extra min of cross-case reuse.")
    lines += ["",m["source_usage"]["counting_note"],
              "Generated minutes and repeated performances are not independent samples. No confidence intervals are claimed.",
              "", "Files: suite.json (frozen case identities/hashes), source_usage.csv (exact reuse counts),",
              "cases/<case>/case_manifest.json, stream_annotations.csv, processed/, demos/ and preview.html.",
              "Evaluation comes next; generation does not select any model or threshold."]
    (out/"report.txt").write_text("\n".join(lines)+"\n")
    body="".join(f"<tr><td>{html.escape(case_id)}</td><td>{html.escape(c['demo_subject'])} → {html.escape(c['stream_subject'])}</td>"
                 f"<td>{c['ways']}</td><td>{c['seconds_per_condition']:g}s</td><td><a href='{c['path']}/preview.html'>Preview</a> · "
                 f"<a href='{c['path']}/report.txt'>Details</a></td></tr>"for case_id,c in m["cases"].items())
    (out/"index.html").write_text("<!doctype html><html lang='en'><meta charset='utf-8'><title>ASL validation suite</title>"
        "<style>body{max-width:1050px;margin:36px auto;padding:0 20px;font:16px/1.6 system-ui;background:#10151e;color:#ecf2fc}"
        "table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:12px;border-bottom:1px solid #44546b}a{color:#64dbcd}</style>"
        f"<h1>{len(m['cases'])} paired validation cases</h1><p>Each case has matching control/mixed streams. Five targets per minute; "
        "the 10-sign cases run twice as long. These are source-linked landmarks, with tracking gaps preserved.</p>"
        "<table><thead><tr><th>Case</th><th>Demonstrations → stream</th><th>Signs</th><th>Each stream</th><th>Inspect</th></tr></thead><tbody>"
        +body+"</tbody></table><p><a href='report.txt'>Source usage report</a> · <a href='suite.json'>Frozen suite manifest</a></p></html>")


def main():
    parser=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--protocol",type=Path,default=REPO_ROOT/"protocols/asl_synthetic_v1")
    parser.add_argument("--data-dir",type=Path)
    parser.add_argument("--seed",type=int,default=0)
    args=parser.parse_args()
    dirs={d:args.data_dir/d for d in ("asl","ipn")}if args.data_dir else None
    try:
        generate_suite(args.out,args.protocol,dirs,args.seed)
    except (OSError,ValueError,KeyError)as exc:
        parser.exit(1,f"suite generation failed: {exc}\n")
    print(f"Saved {args.out}/index.html")


if __name__=="__main__":
    main()
