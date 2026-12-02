import json, sys, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "paper_figures"))
import lecun_style as ls
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
R=json.load(open("pm_show.json")); C=json.load(open("pm_show_cands.json"))["cands"]
geo=json.load(open(str(Path(__file__).resolve().parents[1] / "data" / "pm_episodes.json")))["geometry"]
mm=np.array(geo["maze_map"]); u=geo["unit"]
PL=["flat","hier","kappa","relabel","phidemo","lapa"]
for part,(a,b) in enumerate([(1,5),(6,10)]):
    fig,axs=plt.subplots(b-a+1,6,figsize=(12,2.1*(b-a+1)))
    for r,n in enumerate(range(a,b+1)):
        for c,pl in enumerate(PL):
            ax=axs[r,c]; e=R[f"c{n}_{pl}"]
            for i in range(8):
                for j in range(8):
                    if mm[i,j]: ax.add_patch(Rectangle((j*u-4-2,i*u-4-2),u,u,color="#cfcfcf"))
            p=np.array(e["path"]); ax.plot(p[:,0],p[:,1],color=ls.BLUE if pl=="lapa" else "#555",lw=1)
            la=p[e["seg_end"]]; ax.scatter(la[:,0],la[:,1],s=6,color="k")
            ax.scatter(*e["start"],marker="s",s=20,facecolors="w",edgecolors="k"); ax.scatter(*e["goal"],marker="*",s=40,color="k")
            ax.set_xlim(-2,22); ax.set_ylim(-2,22); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"c{n} {pl} {'OK' if e['success'] else 'x'} {e['steps']}",fontsize=7)
    fig.tight_layout(); fig.savefig(f"pm_show_preview{part}.png",dpi=70)
print("ok")
