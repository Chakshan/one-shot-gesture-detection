"""Static diagnostic plot of saved continuous scores (optional development dependency)."""

import numpy as np

from gesture.config import FPS


def plot_diagnostics(out, methods, points, timeline, manifest, events, title=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(2,2,figsize=(16,9),sharex=True,layout="constrained")
    vocabulary = manifest["vocabulary"]
    colors = dict(zip(vocabulary,plt.get_cmap("tab10").colors[:len(vocabulary)]))
    for row, (method, streams) in enumerate(methods.items()):
        values = np.concatenate([s.distances[np.isfinite(s.distances)] for s in streams])
        high = float(values.max()*1.07)
        for col,s in enumerate(streams):
            ax = axes[row,col]
            times = (s.ends-1)/FPS
            eligible = s.recent_presence >= s.settings.min_recent_presence
            ax.fill_between(times,0,high,where=~eligible,color="#a8adb5",alpha=.28,step="mid")
            for r in timeline[s.video]:
                if r["activity"] in ("target","distractor"):
                    color = colors[r["label"]] if r["activity"] == "target" else "#e9aa30"
                    ax.axvspan(r["start"]/FPS,r["end"]/FPS,color=color,alpha=.18)
            for p in manifest["streams"][s.video]:
                if p["start"]:
                    ax.axvline(p["start"]/FPS,color="#777",alpha=.25,lw=.7,ls=":")
            for k,code in enumerate(vocabulary):
                ax.plot(times,s.distances[:,k],color=colors[code],alpha=.55,lw=.65)
            ax.plot(times,s.distances.min(-1),color="#242a32",lw=1,label="nearest score")
            ax.axhline(points[method]["max_f1"],color="#b32c35",ls="--",lw=1)
            for e in events:
                if e["method"] != method or e["condition"] != s.video or e["policy"] != "max_f1":
                    continue
                i = int(np.searchsorted(s.ends,e["frame"]+1))
                score = s.distances[i,vocabulary.index(e["predicted"])]
                color = "#7b3fb5" if e["tp_during_other_target"] else "#1b846a" if e["outcome"] == "tp" else "#cf2530"
                ax.scatter(e["seconds"],score,color=color,marker="^" if e["outcome"] == "tp" else "x",s=42,zorder=6)
            ax.set(title=f"{method.upper()} · {'targets + NOG' if col==0 else 'targets + NOG + unregistered signs'}",
                   ylabel="Distance (lower is closer)",ylim=(0,high),xlim=(0,manifest["settings"]["seconds"]))
            ax.grid(alpha=.14)
    for ax in axes[-1]:
        ax.set_xlabel("Stream time (seconds)")
    legend = [Line2D([],[],color=c,label=code.removeprefix("A_")) for code,c in colors.items()]
    legend += [Line2D([],[],color="#242a32",label="Nearest score"),
               Line2D([],[],color="#b32c35",ls="--",label="Fitted max-F1 threshold"),
               Patch(color="#a8adb5",alpha=.4,label="Hand-presence gate closed"),
               Patch(color="#e9aa30",alpha=.3,label="Unregistered sign interval"),
               Line2D([],[],color="#1b846a",marker="^",ls="",label="True positive"),
               Line2D([],[],color="#cf2530",marker="x",ls="",label="False positive"),
               Line2D([],[],color="#7b3fb5",marker="^",ls="",label="Grace TP during another target")]
    fig.legend(handles=legend,loc="outside lower center",ncol=4,fontsize=9)
    fig.suptitle((title or "Pipeline check on one paired validation example · thresholds fitted on these same streams")+"\n"
                 f"Colored bands: target intervals; dotted lines: source joins. {len(vocabulary)} unique targets, repeated across conditions.",fontsize=12)
    fig.savefig(out/"diagnostics.png",dpi=140)
    plt.close(fig)
