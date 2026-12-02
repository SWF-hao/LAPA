import glob, json, sys, os
from math import comb
A = os.environ.get("LAPA_RELEASED_ROOT", ".")
fam = sys.argv[1] if len(sys.argv) > 1 else "hjepa3"
seeds = [int(s) for s in (sys.argv[2] if len(sys.argv) > 2 else "42").split(",")]
two = {"hjepa3": "runs_b", "hwm3": "runs_hwm_b"}[fam]
def load(base, h, c, S):
    d = {}
    for f in glob.glob(f"{A}/{base}/h{h}/{c}/{S}_*/results.jsonl"):
        k = f.split("/")[-2]
        for l in open(f):
            r = json.loads(l); d[(h, k, r["task"])] = bool(r["success"])
    return d
def sp(w, l):
    n, k = w + l, min(w, l)
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
for S in ("X3_85", "E75b120"):
    print(f"== {fam} {S} seeds {seeds}")
    for h in seeds:
        base = load(f"runs_{fam}_b", h, "hier", S)
        conds = sorted({f.split("/")[-3] for f in glob.glob(f"{A}/runs_{fam}_b/h{h}/*/{S}_*/results.jsonl")})
        b2 = load(two, h, "hier", S)
        ks2 = [k for k in base if k in b2]
        if ks2:
            print(f"  h{h} 2-level hier n={len(ks2)} {sum(b2[k] for k in ks2)/len(ks2):.3f} vs 3-level hier {sum(base[k] for k in ks2)/len(ks2):.3f}")
        for c in conds:
            d = load(f"runs_{fam}_b", h, c, S); ks = [k for k in d if k in base]
            if not ks: continue
            w = sum(d[k] and not base[k] for k in ks); l = sum(base[k] and not d[k] for k in ks)
            print(f"  h{h} {c:8s} n={len(ks):3d} hier {sum(base[k] for k in ks)/len(ks):.3f} -> {sum(d[k] for k in ks)/len(ks):.3f} (+{w}/-{l}, p={sp(w,l):.4f})")
for h in seeds:
    for f in sorted(glob.glob(f"{A}/runs_{fam}/models/h{h}/route*_r*.json")):
        j = json.load(open(f))
        keep = {k: j[k] for k in j if k in ("level", "fire_high", "fire_low", "competence_share", "dynamics_share", "reached", "n_failed", "n", "tau", "comp", "dyn", "share_comp", "share_dyn")}
        print(os.path.basename(f), keep if keep else list(j)[:20])
