"""Self-contained offline preview of synthetic source landmarks and their annotations."""

import json
from pathlib import Path

import numpy as np

from gesture.config import FPS
from gesture.data.recording import load_recording
from gesture.data.synthetic_metadata import case_metadata_paths


def frames(rec, start=0, end=None):
    end = rec.num_frames if end is None else end
    return [np.round(rec.landmarks[i, :, :2], 5).tolist() if rec.present[i] else None
            for i in range(start, end)]


def write_preview(path, streams, timelines, manifest, demos):
    data = {"fps": manifest["fps"], "size": manifest["image_size"], "seed": manifest["settings"]["seed"],
            "adjacent_gap_s": manifest["settings"]["adjacent_gap_s"],
            "seconds": manifest["settings"]["seconds"], "vocabulary": manifest["vocabulary"],
            "demo_subject": manifest["demo_subject"], "stream_subject": manifest["stream_asl_subject"],
            "streams": {name: {"frames": frames(rec), "annotations": timelines[name],
                                "parts": manifest["streams"][name]} for name, rec in streams.items()},
            "replacements": manifest["replacement_slots"],
            "demos": [{"label": row["label"], "frames": frames(rec, row["start"], row["end"])}
                      for row, rec in zip(manifest["demonstrations"], demos)]}
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    split_label = {"val": "validation", "test": "test"}[manifest["split"]]
    template = HTML.replace("Paired ASL validation example", f"Paired ASL {split_label} example")
    template = template.replace("validation only", f"{split_label} only")
    path.write_text(template.replace("__PAYLOAD__", payload))


def render_preview(example_dir: Path):
    """Render a 10 fps GIF and contact sheet using the optional development Pillow dependency.

    Run: .venv/bin/python -m gesture.data.synthetic_preview runs/asl_detection/validation/example
    These previews do not change the 30 fps model inputs or their missing-frame masks.
    """
    import csv
    from PIL import Image, ImageDraw, ImageFont

    manifest_path, annotations_path = case_metadata_paths(example_dir)
    manifest = json.loads(manifest_path.read_text())
    with annotations_path.open() as f:
        rows = list(csv.DictReader(f))
    rows = [{**r, "start": int(r["start"]), "end": int(r["end"])} for r in rows]
    streams = {name: load_recording(name, "raw", example_dir) for name in ("control", "mixed")}
    colors = {"target": "#47dac6", "distractor": "#ffc36b", "nog": "#729ff0", "idle": "#66758a"}
    edges = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),
             (11,12),(9,13),(13,14),(14,15),(15,16),(13,17),(0,17),(17,18),(18,19),(19,20)]
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 15)
    except OSError:
        font = ImageFont.load_default()
    total = manifest["settings"]["seconds"]

    def draw(seconds):
        frame = min(round(seconds * FPS), streams["control"].num_frames - 1)
        im = Image.new("RGB", (960, 460), "#10151e")
        d = ImageDraw.Draw(im)
        split_label = {"val": "validation", "test": "test"}[manifest["split"]]
        d.text((16, 10), f"Paired ASL {split_label} example   |   {seconds:.2f} / {total:.0f}s   |   ground-truth labels", fill="#ecf2fc", font=font)
        for j, name in enumerate(("control", "mixed")):
            x0, y0, width, height = 16 + j*480, 62, 448, 336
            d.text((x0, 36), "Targets + NOG" if name == "control" else "Targets + NOG + unregistered signs", fill="#ecf2fc", font=font)
            hand = Image.new("RGB", (width, height), "#0d1420")
            hd = ImageDraw.Draw(hand)
            r = next(r for r in rows if r["condition"] == name and r["start"] <= frame < r["end"])
            color = colors[r["activity"]]
            rec = streams[name]
            if rec.present[frame]:
                p = rec.landmarks[frame, :, :2] * [width, height]
                for a,b in edges:
                    hd.line([tuple(p[a]), tuple(p[b])], fill=color, width=3)
                for x,y in p:
                    hd.ellipse((x-2,y-2,x+2,y+2), fill="#ecf2fc")
            else:
                hd.text((145,155), "No hand detected", fill="#aebdd1", font=font)
            im.paste(hand, (x0,y0))
            d.rectangle((x0, y0, x0+width, y0+height), outline="#2c3a4e")
            d.text((x0, 403), f"{r['activity'].upper()}  {r['label']}", fill=color, font=font)
            for a in rows:
                if a["condition"] == name:
                    d.rectangle((x0+a["start"]/FPS/total*width, 432,
                                 x0+a["end"]/FPS/total*width, 445), fill=colors[a["activity"]])
            tick = x0+seconds/total*width
            d.line((tick, 428, tick, 449), fill="white", width=2)
        return im

    images = [draw(i/10).convert("P", palette=Image.Palette.ADAPTIVE, colors=64)
              for i in range(round(total*10))]
    images[0].save(example_dir / "preview.gif", save_all=True, append_images=images[1:],
                   duration=100, loop=0, optimize=False, disposal=2)
    del images
    # Show targets (including the short-gap pair) and both replacement intervals side by side.
    events = [r for r in rows if r["condition"] == "mixed" and r["activity"] in ("target", "distractor")]
    times = [(r["start"]+r["end"])/2/FPS for r in events]
    sheet = Image.new("RGB", (960, 460*len(times)), "#10151e")
    for i,t in enumerate(times):
        sheet.paste(draw(t), (0,460*i))
    sheet.save(example_dir / "overview.png")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Render a GIF and contact sheet for a generated synthetic example")
    parser.add_argument("example", type=Path)
    args = parser.parse_args()
    render_preview(args.example)


HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Paired ASL validation example</title><style>
:root{color-scheme:dark;--bg:#10151e;--panel:#192231;--ink:#ecf2fc;--muted:#aebdd1;--target:#47dac6;--distractor:#ffc36b;--nog:#729ff0;--idle:#66758a}
*{box-sizing:border-box}body{margin:0;padding:28px;font:15px/1.5 system-ui,sans-serif;background:var(--bg);color:var(--ink)}
main{max-width:1280px;margin:auto}h1{font-size:27px;line-height:1.2;margin:6px 0 10px}h2{font-size:18px;margin:0 0 8px}p{margin:6px 0 14px;color:var(--muted)}
.tag{font-size:12px;letter-spacing:.12em;color:var(--target);text-transform:uppercase}.controls,.legend,.jumps{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin:16px 0}
button,select{font:inherit;border:1px solid #44546b;border-radius:7px;background:#243149;color:var(--ink);padding:7px 12px;cursor:pointer}button:hover{background:#35496a}button:focus-visible,input:focus-visible,select:focus-visible{outline:3px solid var(--target)}
#seek{flex:1;min-width:180px;accent-color:var(--target)}#clock{min-width:110px;font-variant-numeric:tabular-nums}.grid{display:grid;grid-template-columns:1fr 1fr;gap:20px}.panel{background:var(--panel);border:1px solid #2c3a4e;border-radius:12px;padding:16px;min-width:0}
.hand{display:block;width:100%;height:auto;background:#0d1420;border-radius:7px}.status{min-height:25px;margin:8px 0;font-weight:600}.source{font-size:12px;color:var(--muted);min-height:38px;overflow-wrap:anywhere}
.timeline{display:block;width:100%;height:62px;cursor:pointer;border-radius:4px;margin-top:8px}.legend span:before{content:'';display:inline-block;width:10px;height:10px;border-radius:3px;background:var(--c);margin-right:6px}.legend{font-size:13px;color:var(--muted)}
.demos{display:grid;grid-template-columns:repeat(5,1fr);gap:12px;margin-top:12px}.demo{background:var(--panel);padding:10px;border-radius:8px;text-align:center}.demo canvas{width:100%;height:auto;display:block}.demo strong{font-size:13px}.jumps button{font-size:13px;padding:5px 9px}small{color:var(--muted)}
@media(max-width:760px){body{padding:16px}.grid{grid-template-columns:1fr}.demos{grid-template-columns:repeat(3,1fr)}h1{font-size:23px}}
</style></head><body><main>
<div class="tag" id="tag">Synthetic ASL · validation only</div>
<h1>One vocabulary. Two matched streams.</h1>
<p id="description"></p>
<div class="controls"><button id="play">Play</button><button id="restart">Restart</button>
<input id="seek" type="range" min="0" step="0.0333333333333" value="0" aria-label="Stream time">
<output id="clock" aria-live="off"></output><label>Speed <select id="speed"><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option></select></label></div>
<div class="legend"><span style="--c:var(--target)">Registered target</span><span style="--c:var(--distractor)">Unregistered sign</span><span style="--c:var(--nog)">NOG</span><span style="--c:var(--idle)">Original idle edge</span><span>│ Source join</span></div>
<div class="grid">
<section class="panel"><h2>Targets + NOG</h2><canvas id="control-hand" class="hand" width="640" height="480" aria-label="Control stream hand landmarks"></canvas>
<div id="control-status" class="status"></div><div id="control-source" class="source"></div><canvas id="control-timeline" class="timeline" width="1100" height="90" aria-label="Control stream timeline"></canvas></section>
<section class="panel"><h2>Targets + NOG + unregistered signs</h2><canvas id="mixed-hand" class="hand" width="640" height="480" aria-label="Mixed stream hand landmarks"></canvas>
<div id="mixed-status" class="status"></div><div id="mixed-source" class="source"></div><canvas id="mixed-timeline" class="timeline" width="1100" height="90" aria-label="Mixed stream timeline"></canvas></section>
</div>
<div class="jumps" id="jumps" aria-label="Jump to an annotated event"></div>
<h2>One demonstration per registered sign</h2><p>Demonstrations come from a different signer. Each card loops its original sign segment during playback.</p>
<div id="demos" class="demos"></div>
<p style="margin-top:20px"><small>These are extracted 2D landmarks. Missing hand detections appear blank; coordinates are unchanged. Both streams are identical outside the listed replacement intervals. Target labels are ground truth, not detector predictions. The adjacent pair keeps all sign frames and has a <span id="gap"></span> s gap after shortening only original idle edges. Hard cuts and IPN/ASL capture differences remain visible.</small></p>
</main><script>
const DATA=__PAYLOAD__;
const colors={target:'#47dac6',distractor:'#ffc36b',nog:'#729ff0',idle:'#66758a'};
const edges=[[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[0,17],[17,18],[18,19],[19,20]];
const name=c=>c.replace(/^A_/,'').replaceAll('_',' ');
const seek=document.getElementById('seek'),play=document.getElementById('play');
let t=0,playing=false,last=null;
seek.max=String(DATA.seconds-1/DATA.fps);
document.getElementById('tag').textContent=`Synthetic ASL · validation only · seed ${DATA.seed}`;
document.getElementById('gap').textContent=String(DATA.adjacent_gap_s);
document.getElementById('description').textContent=`${DATA.seconds} seconds · ${DATA.vocabulary.length} registered signs · demonstrations ${DATA.demo_subject} → ASL stream performer ${DATA.stream_subject}. NOG contributors vary and are shown below each stream.`;
for(const demo of DATA.demos){const el=document.createElement('div');el.className='demo';const c=document.createElement('canvas');c.width=240;c.height=180;c.setAttribute('aria-label',`Demonstration ${name(demo.label)}`);el.append(c);const label=document.createElement('strong');label.textContent=name(demo.label);el.append(label);document.getElementById('demos').append(el);demo.canvas=c;}
function skeleton(canvas,points,color){const c=canvas.getContext('2d'),w=canvas.width,h=canvas.height;c.fillStyle='#0d1420';c.fillRect(0,0,w,h);c.strokeStyle='#1d2b40';c.lineWidth=1;for(let x=0;x<w;x+=w/4){c.beginPath();c.moveTo(x,0);c.lineTo(x,h);c.stroke();}for(let y=0;y<h;y+=h/4){c.beginPath();c.moveTo(0,y);c.lineTo(w,y);c.stroke();}
if(!points){c.fillStyle='#aebdd1';c.font=`${w>300?20:12}px system-ui`;c.textAlign='center';c.fillText('No hand detected',w/2,h/2);return;}
c.strokeStyle=color;c.lineWidth=w>300?4:2;for(const[a,b]of edges){c.beginPath();c.moveTo(points[a][0]*w,points[a][1]*h);c.lineTo(points[b][0]*w,points[b][1]*h);c.stroke();}c.fillStyle='#ecf2fc';for(const p of points){c.beginPath();c.arc(p[0]*w,p[1]*h,w>300?4:2,0,Math.PI*2);c.fill();}}
function timeline(condition){const canvas=document.getElementById(condition+'-timeline'),c=canvas.getContext('2d'),w=canvas.width,h=canvas.height;c.clearRect(0,0,w,h);const scale=w/(DATA.seconds*DATA.fps);for(const r of DATA.streams[condition].annotations){c.fillStyle=colors[r.activity];c.fillRect(r.start*scale,8,(r.end-r.start)*scale,42);}c.strokeStyle='#0d1420';c.lineWidth=1;for(const p of DATA.streams[condition].parts){c.beginPath();c.moveTo(p.start*scale,8);c.lineTo(p.start*scale,50);c.stroke();}c.font='18px system-ui';c.fillStyle='#aebdd1';c.textAlign='center';for(let s=0;s<=DATA.seconds;s+=10){const x=s/DATA.seconds*w;c.fillText(String(s)+'s',Math.max(16,Math.min(w-22,x)),78);}c.strokeStyle='#fff';c.lineWidth=3;c.beginPath();c.moveTo(t/DATA.seconds*w,0);c.lineTo(t/DATA.seconds*w,57);c.stroke();}
function draw(){let frame=Math.min(Math.floor(t*DATA.fps),DATA.streams.control.frames.length-1);seek.value=String(t);document.getElementById('clock').textContent=`${t.toFixed(2)} / ${DATA.seconds.toFixed(0)} s`;
for(const condition of ['control','mixed']){const stream=DATA.streams[condition],r=stream.annotations.find(r=>r.start<=frame&&frame<r.end),part=stream.parts.find(p=>p.start<=frame&&frame<p.end);skeleton(document.getElementById(condition+'-hand'),stream.frames[frame],colors[r.activity]);const status=document.getElementById(condition+'-status');status.textContent=(r.activity==='target'?'TARGET · ':r.activity==='distractor'?'UNREGISTERED · ':r.activity==='nog'?'NOG':'IDLE')+((r.activity==='target'||r.activity==='distractor')?name(r.label):'');status.style.color=colors[r.activity];document.getElementById(condition+'-source').textContent=`${part.subject} · ${part.video} · source frame ${part.source_start+frame-part.start}${stream.frames[frame]?'':' · no hand detected'}`;timeline(condition);}
for(const demo of DATA.demos){skeleton(demo.canvas,demo.frames[Math.floor(t*DATA.fps)%demo.frames.length],colors.target);}}
function jump(seconds){t=Math.max(0,Math.min(DATA.seconds-1/DATA.fps,seconds));draw();}
function button(label,seconds){const b=document.createElement('button');b.textContent=label;b.addEventListener('click',()=>{playing=false;play.textContent='Play';jump(seconds);});document.getElementById('jumps').append(b);}
for(const r of DATA.streams.control.annotations.filter(r=>r.activity==='target'))button(`${name(r.label)} · ${(r.start/DATA.fps).toFixed(1)}s`,r.start/DATA.fps);
for(const r of DATA.replacements)button(`Unregistered ${name(r.unregistered_sign)} · ${(r.start/DATA.fps).toFixed(1)}s`,(r.start+r.end)/2/DATA.fps);
seek.addEventListener('input',()=>jump(Number(seek.value)));play.addEventListener('click',()=>{playing=!playing;play.textContent=playing?'Pause':'Play';last=null;});document.getElementById('restart').addEventListener('click',()=>jump(0));
for(const condition of ['control','mixed']){const c=document.getElementById(condition+'-timeline');c.addEventListener('click',e=>jump((e.clientX-c.getBoundingClientRect().left)/c.getBoundingClientRect().width*DATA.seconds));}
function tick(now){if(playing&&last!==null){t+=(now-last)/1000*Number(document.getElementById('speed').value);if(t>=DATA.seconds){t=DATA.seconds-1/DATA.fps;playing=false;play.textContent='Play';}draw();}last=now;requestAnimationFrame(tick);}draw();requestAnimationFrame(tick);
</script></body></html>
"""
