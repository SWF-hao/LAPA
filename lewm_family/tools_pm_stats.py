import os
import json, glob, random, collections
E = os.environ.get("LAPA_ROOT", ".") + "/runs/pointmaze/eval"
def load(m, G):
    out = {}
    for f in glob.glob(f"{E}/h?_{m}_G{G}_full_s*/result.json"):
        p = f.split("/")[-2]; h = p[:2]; s = p.rsplit("_s", 1)[1]
        for i, r in enumerate(json.load(open(f))["records"]): out[(h, s, i)] = float(r["success"])
    return out
def flat(G):
    out = {}
    for f in glob.glob(f"{E}/ntflat_G{G}_full_s*/result.json"):
        s = f.split("/")[-2].rsplit("_s", 1)[1]
        for i, r in enumerate(json.load(open(f))["records"]): out[s, i] = float(r["success"])
    return out
def test(a, b, n=20000, seed=0):
    k = sorted(set(a) & set(b)); d = [a[x] - b[x] for x in k]; m = sum(d) / len(d)
    rng = random.Random(seed); c = 0
    for _ in range(n):
        if abs(sum(x if rng.random() < .5 else -x for x in d)) / len(d) >= abs(m) - 1e-12: c += 1
    bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(2000))
    return 100 * m, 100 * bs[50], 100 * bs[1949], (c + 1) / (n + 1), len(k)
pairs = [("ours1", "hier"), ("ours1", "hierK1"), ("ours1", "hierRelabel"), ("ours1", "hierPhiExp"), ("ours1", "ctrl2x"),
         ("ours1", "hierPhi"), ("hierPhi", "hier"), ("hierL1ft", "hier"), ("hierL1ftPhi", "hierPhi"), ("hierK1", "hier"),
         ("hierRelabel", "hier"), ("hierPhiExp", "hier"), ("hierPhi", "hierPhiExp"), ("hierL1ftExp", "hier")]
for G in [25, 50, 100, 150]:
    for a, b in pairs:
        A, B = load("nt" + a, G), load("nt" + b, G)
        print("G%-4d %-12s vs %-12s %+6.1f [%+5.1f,%+5.1f] p=%.4f n=%d" % ((G, a, b) + test(A, B)))
    F = flat(G); O = load("ntours1", G)
    Fx = {k: F[k[1], k[2]] for k in O if (k[1], k[2]) in F}
    print("G%-4d %-12s vs %-12s %+6.1f [%+5.1f,%+5.1f] p=%.4f n=%d" % ((G, "ours1", "flat") + test(O, Fx)))
