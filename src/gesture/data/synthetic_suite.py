"""Freeze paired synthetic ASL evaluation cases with explicit coverage and source reuse.

    .venv/bin/python -m gesture.data.synthetic_suite --layout expanded --out runs/asl_detection/validation/streams
    .venv/bin/python -m gesture.data.synthetic_suite --layout pilot --out runs/asl_detection/archive/validation_pilot/reproduced
    .venv/bin/python -m gesture.data.synthetic_suite --split test --layout expanded --seed 1000 --out runs/asl_detection/test/streams

Each case has a control/mixed pair and its own original cross-person demonstrations.
5-way: 60s, five unique target events, two unregistered signs. 10-way: 120s, ten target
events, four unregistered signs. Source-frame reuse is forbidden within each stream and
explicitly measured across cases. Selection uses source eligibility, never model scores.
Only the explicitly selected evaluation split is used. No inference, interpolation, or tracking-quality filtering of
ASL stream performances. The expanded layout has twelve cases per vocabulary size,
balanced eligible signer pairs, coverage-based ASL selection and five-second replacement
buffers. Generated outputs are immutable; use a new directory to repeat.
"""

import argparse
import csv
import html
import itertools
import json
import tempfile
from collections import Counter,defaultdict
from functools import lru_cache
from math import comb
from pathlib import Path

from gesture.config import ASL_DIR,ASL_SOURCE_SPLITS,FPS,IPN_DIR
from gesture.data.audit import digest,json_text
from gesture.data.synthetic import ExampleSettings,Sources,write_example
from gesture.data.synthetic_metadata import CASE_MANIFEST
from gesture.data.synthetic_selection import SelectionHistory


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


def eligible_pairs(instances,ways):
    """Require enough shared targets and distinct stream signs for two distractors/minute."""
    streams,supports=defaultdict(set),defaultdict(set)
    for row in instances:
        streams[row["subject"]].add(row["label"])
        if row["support_eligible"]:
            supports[row["subject"]].add(row["label"])
    return [{"demo_subject":a,"stream_subject":b,"common_signs":len(supports[a]&streams[b])}
            for a in sorted(supports) for b in sorted(streams)
            if a!=b and len(streams[b])>=ways+ways*2//5 and len(supports[a]&streams[b])>=ways]


def balanced_pairs(instances,ways,count=12):
    eligible=eligible_pairs(instances,ways)
    if not isinstance(count,int) or count<1 or len(eligible)<count:
        raise ValueError(f"need {count} eligible {ways}-way signer pairs; found {len(eligible)}")
    people=sorted({r["subject"] for r in instances})
    if count%len(people)==0:
        degree=count//len(people)
        # Exact balanced bipartite selection without enumerating 30-choose-12 test pairings.
        outgoing=[[i for i,pair in enumerate(eligible) if pair["demo_subject"]==person] for person in people]
        person_index={person:i for i,person in enumerate(people)}
        @lru_cache(None)
        def solve(row,counts):
            if row==len(people):
                return (0,()) if all(n==degree for n in counts) else None
            best=None
            for indices in itertools.combinations(outgoing[row],degree):
                updated=list(counts)
                for i in indices:updated[person_index[eligible[i]["stream_subject"]]]+=1
                if max(updated)>degree:continue
                rest=solve(row+1,tuple(updated))
                if rest is None:continue
                candidate=(sum(eligible[i]["common_signs"] for i in indices)+rest[0],indices+rest[1])
                if best is None or candidate[0]>best[0] or (candidate[0]==best[0] and candidate[1]<best[1]):
                    best=candidate
            return best
        result=solve(0,(0,)*len(people))
        if result is not None:return [eligible[i] for i in result[1]]
    if comb(len(eligible),count)>1_000_000:
        raise ValueError("pair inventory has no perfectly balanced selection; choose a smaller case count")
    def rank(group):
        demos=Counter(p["demo_subject"] for p in group)
        streams=Counter(p["stream_subject"] for p in group)
        # Lexicographically maximize sorted counts: cover people, then balance their exposure.
        return (tuple(sorted(streams[p] for p in people)),tuple(sorted(demos[p] for p in people)),
                sum(p["common_signs"] for p in group))
    # Source eligibility only, deterministic lexicographic ties; no model scores or tracking filter.
    return list(max(itertools.combinations(eligible,count),key=rank))


def suite_coverage(examples,sources,instances):
    available_signs={r["label"] for r in instances}
    coverage={"available_asl_recordings":len(instances),"available_asl_signs":len(available_signs),
              "available_asl_people":sorted({r["subject"] for r in instances}),
              "eligible_pair_counts":{f"{ways}way":len(eligible_pairs(instances,ways)) for ways in (5,10)}}
    for ways in (None,5,10):
        selected=[m for m in examples.values() if ways is None or m["settings"]["ways"]==ways]
        demo_people,stream_people=Counter(),Counter()
        signs={role:set() for role in ("target","distractor","demonstration")}
        recordings={role:set() for role in signs}
        target_events=poor_tracking=0
        for m in selected:
            demo_people[m["demo_subject"]]+=1
            stream_people[m["stream_asl_subject"]]+=1
            for demo in m["demonstrations"]:
                signs["demonstration"].add(demo["label"])
                recordings["demonstration"].add(demo["video"])
            for part in m["streams"]["mixed"]:
                if part["dataset"]!="asl":
                    continue
                rec=sources.get("asl",part["video"])
                code,a,b=next((str(c),int(a),int(b)) for c,(a,b) in zip(rec.labels,rec.bounds) if c!="A00")
                role=part["kind"]
                signs[role].add(code);recordings[role].add(rec.video)
                if role=="target":
                    target_events+=1
                    poor_tracking+=int(rec.present[a:b].mean()<sources.manifest["rules"]["min_demo_presence"])
        coverage["all" if ways is None else f"{ways}way"]={
            "cases":len(selected),"demo_cases_by_person":dict(sorted(demo_people.items())),
            "stream_cases_by_person":dict(sorted(stream_people.items())),
            "target_events_per_condition":target_events,
            "target_events_below_demo_presence_rule":poor_tracking,
            "unique_signs_by_role":{k:sorted(v) for k,v in signs.items()},
            "unique_recordings_by_role":{k:len(v) for k,v in recordings.items()},
            "available_signs_not_used_as_targets":sorted(available_signs-signs["target"])}
    return coverage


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


def generate_suite(out,protocol=ASL_SOURCE_SPLITS,data_dirs=None,seed=0,pair_count=3,layout="pilot",split="val"):
    if out.exists():
        raise FileExistsError(f"{out} exists; choose a new output directory")
    sources=Sources(protocol,data_dirs or {"asl":ASL_DIR,"ipn":IPN_DIR},split=split)
    if layout not in ("pilot","expanded"):
        raise ValueError("layout must be pilot or expanded")
    instances=sources.asl_instances()
    if layout=="pilot":
        pairs=choose_pairs(instances,pair_count)
        plan=[(f"pair_{i+1}_{ways}way",pair,ways) for i,pair in enumerate(pairs) for ways in (5,10)]
        selection=None
        margin=3.
    else:
        by_ways={ways:balanced_pairs(instances,ways) for ways in (5,10)}
        pairs={f"{ways}way":group for ways,group in by_ways.items()}
        plan=[(f"case_{i+1:02d}_{ways}way",by_ways[ways][i],ways) for i in range(12) for ways in (5,10)]
        selection=SelectionHistory()
        margin=5.
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".suite-",dir=out.parent)as temporary:
        stage=Path(temporary)
        specs,examples={},{}
        for i,(case_id,pair,ways) in enumerate(plan):
            relative=f"cases/{case_id}"
            settings=ExampleSettings(seed=seed+i,seconds=12.*ways,ways=ways,distractor_events=ways*2//5,
                                     replacement_margin_s=margin,
                                     demo_subject=pair["demo_subject"],stream_subject=pair["stream_subject"])
            print(f"Generating {case_id}: {pair['demo_subject']} -> {pair['stream_subject']}",flush=True)
            m=write_example(sources,settings,stage/relative,selection)
            if selection is not None:
                selection.observe(m,sources)
            examples[case_id]=m
            specs[case_id]={"path":relative,"case_manifest_sha256":digest(stage/relative/CASE_MANIFEST),
                            "ways":ways,"seconds_per_condition":settings.seconds,"seed":settings.seed,
                            "demo_subject":pair["demo_subject"],"stream_subject":pair["stream_subject"],
                            "vocabulary":m["vocabulary"],"distractor_events":settings.distractor_events}
        rows,usage=source_usage(examples,sources)
        manifest={"schema_version":1,"purpose":"fixed development validation suite; no held-out performance claims",
                  "layout":layout,"suite_version":2 if layout=="expanded" else 1,
                  "seed":seed,"pairs":pairs,"cases":specs,"case_order":list(specs),"conditions":["control","mixed"],
                  "protocol_sha256":{n:digest(protocol/n)for n in ("splits.json","recordings.csv")},
                  "code_sha256":digest(Path(__file__)),"source_usage":usage,
                  "pair_selection_rule":("balance stream-person counts, then demo-person counts, then common signs; lexicographic ties"
                                         if layout=="expanded" else
                                         "maximize participant coverage, then distinct stream people, distinct demo people, common signs; lexicographic ties"),
                  "coverage":suite_coverage(examples,sources,instances),
                  "rules":{"seconds_per_target":12,"distractors_per_minute":2,"adjacent_gap_s":.3,
                           "replacement_margin_s":margin,
                           "background_crop_min_presence":.5,"stream_tracking_filter":"none",
                           "background_reuse":"forbidden within a stream; measured across cases"}}
        if split=="test":
            manifest["split"]="test"
            manifest["purpose"]="held-out test suite; apply validation-selected thresholds without fitting"
        (stage/"suite.json").write_text(json_text(manifest))
        with (stage/"source_usage.csv").open("w",newline="")as f:
            writer=csv.DictWriter(f,rows[0].keys(),lineterminator="\n")
            writer.writeheader();writer.writerows(rows)
        write_suite_report(stage,manifest,split=split)
        if out.exists():
            raise FileExistsError(out)
        stage.rename(out)
    return manifest


def write_suite_report(out,m,split="val"):
    split_label="validation" if split=="val" else "test"
    total=sum(c["seconds_per_condition"]for c in m["cases"].values())/60
    lines=[f"Synthetic ASL {split_label} suite","",f"Cases: {len(m['cases'])}; generated streams: {2*len(m['cases'])}",
           f"Duration: {total:.1f} minutes per condition; {2*total:.1f} evaluated minutes including paired sharing.",
           ("No training/test sources." if split=="val" else "Reserved test sources only; no training/validation sources.")+
           " All assigned stream performances retain original tracking gaps.",
           "One 0.3s adjacent-target gap per case; other targets are sparse. No model scores used for selection.",""]
    if "replacement_margin_s" in m["rules"]:
        lines.insert(-1,f"Replacement buffers: {m['rules']['replacement_margin_s']:g}s before/after each distractor, measured to target clip edges.")
    for case_id,c in m["cases"].items():
        lines.append(f"{case_id}: {c['demo_subject']} -> {c['stream_subject']}; {c['ways']} signs; "
                     f"{c['seconds_per_condition']:g}s per condition; {c['distractor_events']} distractors in mixed; seed {c['seed']}.")
    if "coverage" in m:
        coverage=m["coverage"]
        lines += ["","ASL coverage (paired target performances counted once)",
                  f"Available: {coverage['available_asl_recordings']} clips; {coverage['available_asl_signs']} signs; "
                  f"{len(coverage['available_asl_people'])} people."]
        for group in ("all","5way","10way"):
            c=coverage[group]
            lines += [f"  {group}: {c['cases']} cases; {c['target_events_per_condition']} target events per condition; "
                      f"{len(c['unique_signs_by_role']['target'])} distinct target signs; "
                      f"{c['unique_recordings_by_role']['target']} distinct target recordings.",
                      f"    Stream cases: {c['stream_cases_by_person']}",f"    Demo cases: {c['demo_cases_by_person']}",
                      f"    Target performances below the demo-presence threshold (retained): {c['target_events_below_demo_presence_rule']}"]
        lines.append(f"  {split_label.capitalize()} signs not used as targets: {coverage['all']['available_signs_not_used_as_targets']}")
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
              "Generation does not select any model or threshold."]
    (out/"report.txt").write_text("\n".join(lines)+"\n")
    body="".join(f"<tr><td>{html.escape(case_id)}</td><td>{html.escape(c['demo_subject'])} → {html.escape(c['stream_subject'])}</td>"
                 f"<td>{c['ways']}</td><td>{c['seconds_per_condition']:g}s</td><td><a href='{c['path']}/preview.html'>Preview</a> · "
                 f"<a href='{c['path']}/report.txt'>Details</a></td></tr>"for case_id,c in m["cases"].items())
    coverage_html=""
    if "coverage" in m:
        coverage=m["coverage"]
        c=coverage["all"]
        coverage_html=(f"<p>{c['target_events_per_condition']} target events per condition, "
                       f"{len(c['unique_signs_by_role']['target'])} distinct signs and "
                       f"{c['unique_recordings_by_role']['target']} distinct target recordings. "
                       f"Five-way streams cover {len(coverage['5way']['stream_cases_by_person'])} people; "
                       f"ten-way streams cover {len(coverage['10way']['stream_cases_by_person'])} people.</p>"
                       "<p>Control and mixed streams share target performances and most background. "
                       "Source footage is also reused across cases; generated minutes are not independent exposure.</p>")
    (out/"index.html").write_text(f"<!doctype html><html lang='en'><meta charset='utf-8'><title>ASL {split_label} suite</title>"
        "<style>body{max-width:1050px;margin:36px auto;padding:0 20px;font:16px/1.6 system-ui;background:#10151e;color:#ecf2fc}"
        "table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:12px;border-bottom:1px solid #44546b}a{color:#64dbcd}</style>"
        f"<h1>{len(m['cases'])} paired {split_label} cases</h1><p>Each case has matching control/mixed streams. Five targets per minute; "
        "the 10-sign cases run twice as long. These are source-linked landmarks, with tracking gaps preserved.</p>"
        +coverage_html+
        "<table><thead><tr><th>Case</th><th>Demonstrations → stream</th><th>Signs</th><th>Each stream</th><th>Inspect</th></tr></thead><tbody>"
        +body+"</tbody></table><p><a href='report.txt'>Source usage report</a> · <a href='suite.json'>Frozen suite manifest</a></p></html>")


def main():
    parser=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--source-splits",dest="protocol",metavar="DIR",type=Path,default=ASL_SOURCE_SPLITS,
                        help="frozen source assignments and audit directory")
    parser.add_argument("--data-dir",type=Path)
    parser.add_argument("--seed",type=int,default=0)
    parser.add_argument("--split",choices=("val","test"),default="val")
    parser.add_argument("--layout",choices=("pilot","expanded"),default="pilot",
                        help="pilot: original six cases; expanded: twelve cases per vocabulary size with 5s buffers")
    args=parser.parse_args()
    dirs={d:args.data_dir/d for d in ("asl","ipn")}if args.data_dir else None
    try:
        generate_suite(args.out,args.protocol,dirs,args.seed,layout=args.layout,split=args.split)
    except (OSError,ValueError,KeyError)as exc:
        parser.exit(1,f"suite generation failed: {exc}\n")
    print(f"Saved {args.out}/index.html")


if __name__=="__main__":
    main()
