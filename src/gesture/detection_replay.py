"""Render a focused, annotated replay from saved detection scores; no new inference.

    .venv/bin/python -m gesture.detection_replay \
      --example runs/asl_detection/archive/validation_pilot/val_5way_s0 \
      --results runs/asl_detection/archive/validation_pilot/val_5way_s0_detection \
      --out runs/asl_detection/archive/validation_pilot/north_timing_replayed

Uses the optional development Pillow dependency. Writes normal/half-speed GIFs and an
HTML viewer. The frame timestamps, annotations and match counts refer to original 30fps
stream time. GIF delays are quantized to 10ms while preserving cumulative playback time.
"""

import argparse
import csv
import json
import tempfile
from pathlib import Path

import numpy as np

from gesture.config import FPS
from gesture.data.audit import digest, json_text
from gesture.data.recording import load_recording, recording_path
from gesture.data.synthetic_metadata import case_metadata_paths
from gesture.evaluation import trigger
from gesture.synthetic_detection import load_scores


def match_runs(stream, tau, gesture):
    """Positive score #1 starts a run: three scores span TWO scoring intervals."""
    k = stream.gestures.index(gesture)
    eligible = stream.recent_presence >= stream.settings.min_recent_presence
    gated = np.where(eligible[:,None],stream.distances,np.inf)
    matching = (gated.argmin(-1)==k) & (gated[:,k]<tau)
    runs = np.zeros(len(matching),int)
    count=0
    for i,yes in enumerate(matching):
        count=count+1 if yes else 0
        runs[i]=count
    frames = stream.ends[runs==stream.settings.persistence_steps]-1
    expected = [d.frame for d in trigger(stream.ends,gated,np.full(len(stream.gestures),tau),
                                       stream.settings.persistence_steps) if d.gesture==k]
    np.testing.assert_array_equal(frames,expected)
    return runs


def gif_delays(frames, speed=1.):
    if frames<1 or not np.isfinite(speed) or speed<=0:
        raise ValueError("positive frame count and playback speed required")
    boundaries=np.rint(np.arange(frames+1)*100/FPS/speed).astype(int)*10
    delays=np.diff(boundaries)
    if (delays<=0).any():
        raise ValueError("playback speed is too fast for GIF timing")
    return delays.tolist()


def render_replay(example, results, out, start=23.8, end=26.8):
    from PIL import Image,ImageDraw,ImageFont

    gesture="A_NORTH"

    if out.exists():
        raise FileExistsError(f"{out} exists; choose a new output directory")
    manifest_path, annotations_path = case_metadata_paths(example)
    manifest=json.loads(manifest_path.read_text())
    config=json.loads((results/"config.json").read_text())
    key = config["cache_key"]
    if digest(manifest_path)!=key.get("case_manifest_sha256", key.get("example_sha256")):
        raise ValueError("example differs from scored example")
    if digest(annotations_path)!=key.get("stream_annotations_sha256", key.get("timeline_sha256")):
        raise ValueError("annotations differ from scored example")
    if digest(results/"scores_encoder.npz")!=config["score_sha256"]["encoder"]:
        raise ValueError("score archive differs from recorded hash")
    if digest(recording_path("mixed","raw",example))!=manifest["output_sha256"]["mixed"]:
        raise ValueError("stream differs from scored example")
    stream=next(s for s in load_scores(results/"scores_encoder.npz") if s.video=="mixed")
    rec=load_recording("mixed","raw",example)
    summary=json.loads((results/"summary.json").read_text())
    tau=summary["encoder"]["max_f1"]["threshold"]
    with annotations_path.open() as f:
        timeline=[{**r,"start":int(r["start"]),"end":int(r["end"])} for r in csv.DictReader(f)
                  if r["condition"]=="mixed"]
    target=next(r for r in timeline if r["label"]==gesture)
    k=stream.gestures.index(gesture)
    last_target_frame=target["end"]-1
    runs=match_runs(stream,tau,gesture)
    fired=(stream.ends[runs==stream.settings.persistence_steps]-1).tolist()
    relevant=[f for f in fired if target["start"]<=f<target["end"]+stream.settings.grace_frames]
    if len(relevant)!=1:
        raise ValueError("replay requires exactly one matching target detection")
    fire=relevant[0]
    fire_index=int(np.flatnonzero(stream.ends==fire+1)[0])
    match_frames=(stream.ends[fire_index-stream.settings.persistence_steps+1:fire_index+1]-1).tolist()
    first,last=round(start*FPS),round(end*FPS)
    if not 0<=first<match_frames[0]<=fire<last<=rec.num_frames:
        raise ValueError("replay interval must contain the match sequence inside the stream")
    next_target=next((r for r in timeline if r["activity"]=="target" and r["start"]>=target["end"]),None)
    details={"gesture":gesture,"first_frame":first,"end_exclusive":last,"fps":FPS,"threshold":tau,
             "source_results_sha256":digest(results/"config.json"),"source_case_manifest_sha256":digest(manifest_path),
             "last_annotated_target_frame":last_target_frame,"detection_frame":fire,
             "delay_after_last_target_frame_s":(fire-last_target_frame)/FPS,
             "matching_score_frames":match_frames,
             "elapsed_first_to_third_match_s":(match_frames[-1]-match_frames[0])/FPS,
             "time_to_first_match_after_last_target_frame_s":(match_frames[0]-last_target_frame)/FPS,
             "next_target":next_target["label"] if next_target else None,
             "next_target_start_frame":next_target["start"] if next_target else None,
             "playback_note":"all original frames; no interpolation or model/scoring changes"}
    try:
        font=ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc",19)
        small=ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc",15)
        large=ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc",27)
    except OSError:
        font=small=large=ImageFont.load_default()
    edges=[(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),
           (11,12),(9,13),(13,14),(14,15),(15,16),(13,17),(0,17),(17,18),(18,19),(19,20)]

    def draw(frame):
        im=Image.new("RGB",(1000,650),"#10151e")
        d=ImageDraw.Draw(im)
        d.text((20,14),"Late detection replay  |  saved encoder scores",font=large,fill="#ecf2fc")
        d.text((20,52),f"Original stream time {frame/FPS:.3f}s  |  frame {frame}",font=font,fill="#b5c3d7")
        annotation=next(r for r in timeline if r["start"]<=frame<r["end"])
        current=annotation["label"].removeprefix("A_") if annotation["activity"]=="target" else "Gap / idle"
        color="#47dac6" if annotation["label"]==gesture else "#69b4ff"
        hand=Image.new("RGB",(480,360),"#0d1420")
        hd=ImageDraw.Draw(hand)
        if rec.present[frame]:
            pts=rec.landmarks[frame,:,:2]*[480,360]
            for a,b in edges:
                hd.line([tuple(pts[a]),tuple(pts[b])],fill=color,width=4)
            for x,y in pts:
                hd.ellipse((x-3,y-3,x+3,y+3),fill="white")
        else:
            hd.text((150,165),"No hand detected",font=font,fill="#b5c3d7")
        im.paste(hand,(20,100))
        d.text((20,470),f"Annotated activity: {current}",font=font,fill=color)
        i=int(np.searchsorted(stream.ends,frame+1,side="right")-1)
        if i<0:
            raise ValueError("replay starts before first scoring step")
        eligible=stream.recent_presence[i]>=stream.settings.min_recent_presence
        closest=stream.gestures[int(stream.distances[i].argmin())].removeprefix("A_")
        d.text((530,104),f"Latest scored frame: {stream.ends[i]-1}",font=font,fill="#ecf2fc")
        d.text((530,140),f"Closest registered sign: {closest}",font=font,fill="#ecf2fc")
        d.text((530,176),f"NORTH distance: {stream.distances[i,k]:.3f}  |  threshold: {tau:.3f}",font=small,fill="#b5c3d7")
        d.text((530,206),f"Hand-presence gate: {'OPEN' if eligible else 'CLOSED'}",font=font,fill="#b5c3d7")
        count=int(runs[i])
        d.text((530,248),f"Consecutive NORTH matches: {min(count,3)} / 3",font=font,fill="#47dac6" if count else "#b5c3d7")
        for n in range(3):
            x=530+n*135
            d.rounded_rectangle((x,284,x+120,330),radius=6,fill="#277c70" if count>n else "#28354a")
            d.text((x+42,292),str(n+1),font=large,fill="#ecf2fc")
        if frame>=fire:
            d.text((530,356),f"NORTH FIRED at {fire/FPS:.3f}s",font=font,fill="#d0a1ff")
            d.text((530,392),f"{(fire-last_target_frame)/FPS:.3f}s after its last labeled frame",font=font,fill="#d0a1ff")
        elif frame>last_target_frame:
            d.text((530,356),f"Time since NORTH ended: {(frame-last_target_frame)/FPS:.3f}s",font=font,fill="#ffc36b")
        d.text((530,436),"Rule counts the first positive as match #1.",font=small,fill="#b5c3d7")
        d.text((530,462),"3 scores span 2 intervals = 0.133s at 15 Hz.",font=small,fill="#b5c3d7")
        x0,x1=20,980
        scale=lambda f:x0+(f-first)/(last-first)*(x1-x0)
        for row in timeline:
            a,b=max(first,row["start"]),min(last,row["end"])
            if a<b:
                fill="#277c70" if row["label"]==gesture else "#2e658b" if row["activity"]=="target" else "#445165"
                d.rectangle((scale(a),522,scale(b),552),fill=fill)
        for f in match_frames:
            d.ellipse((scale(f)-4,568,scale(f)+4,576),fill="#d0a1ff")
        d.line((scale(last_target_frame),514,scale(last_target_frame),582),fill="#ffc36b",width=2)
        d.line((scale(fire),514,scale(fire),582),fill="#d0a1ff",width=2)
        d.line((scale(frame),510,scale(frame),584),fill="white",width=3)
        d.text((20,594),"Gold: last NORTH frame   |   Purple: detection and 3 match samples   |   White: replay position",font=small,fill="#b5c3d7")
        return im

    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".replay-",dir=out.parent)as temporary:
        stage=Path(temporary)
        images=[draw(f).convert("P",palette=Image.Palette.ADAPTIVE,colors=96)for f in range(first,last)]
        for name,speed in (("normal",1.),("half_speed",.5)):
            images[0].save(stage/f"{name}.gif",save_all=True,append_images=images[1:],
                           duration=gif_delays(len(images),speed),loop=0,optimize=False,disposal=2)
        draw(fire).save(stage/"firing_moment.png")
        (stage/"timing.json").write_text(json_text(details))
        (stage/"preview.html").write_text("""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NORTH detection timing</title><style>body{margin:24px;background:#10151e;color:#ecf2fc;font:16px/1.5 system-ui}main{max-width:1000px;margin:auto}button{font:inherit;padding:8px 16px;margin-right:10px;cursor:pointer}img{display:block;max-width:100%;margin-top:20px}p{color:#b5c3d7}</style>
<main><h1>NORTH detection timing</h1><p>Saved landmarks and scores. Original timestamps remain visible at both playback speeds.</p>
<button onclick="document.getElementById('replay').src='normal.gif'">Normal speed</button><button onclick="document.getElementById('replay').src='half_speed.gif'">Half speed</button>
<img id="replay" src="half_speed.gif" alt="Hand animation, current annotation, consecutive match counter and detection timing">
<p>3 positive samples at 25.500, 25.567, 25.633 s. NORTH's last labeled frame is 25.133 s. The event is accepted under the existing 0.5 s grace rule while GUN3 is underway.</p></main></html>""")
        if out.exists():
            raise FileExistsError(out)
        stage.rename(out)
    return details


def main():
    parser=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--example",type=Path,required=True)
    parser.add_argument("--results",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    details=render_replay(args.example,args.results,args.out)
    print(json_text(details))
    print(f"Saved {args.out}/preview.html")


if __name__=="__main__":
    main()
