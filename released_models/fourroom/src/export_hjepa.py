import glob, json, re, os
A = os.environ.get("LAPA_RELEASED_ROOT", ".")
out = {"outcomes": {}, "routes": {}}
for f in glob.glob(f"{A}/runs_b/h*/*/*/results.jsonl"):
    h, c, sk = f.split("/")[-4:-1]
    m = re.fullmatch(r"(.+)_(\d\d)", sk); s, k = m.group(1), int(m.group(2))
    d = out["outcomes"].setdefault(s, {}).setdefault(c, {}).setdefault(h, {})
    for l in open(f):
        r = json.loads(l.replace("NaN", "null"))
        d[str(k * 25 + r["task"])] = int(bool(r["success"]))
for f in glob.glob(f"{A}/runs_b/h*/flat/*/metrics.yaml"):
    h, c, sk = f.split("/")[-4:-1]
    m = re.fullmatch(r"(.+)_(\d\d)", sk); s, k = m.group(1), int(m.group(2))
    txt = open(f).read().split("episode_successes:")[1]
    vals = []
    for line in txt.splitlines()[1:]:
        if not line.startswith("- "): break
        vals.append(int(line[2:].strip() == "true"))
    d = out["outcomes"].setdefault(s, {}).setdefault("flat", {}).setdefault(h, {})
    for i, v in enumerate(vals): d[str(k * 25 + i)] = v
for h in (42, 43, 44):
    for r in ("route_r0", "route_r1"):
        j = json.load(open(f"{A}/runs/models/h{h}/{r}.json"))
        out["routes"].setdefault(f"h{h}", {})[r] = {k: j[k] for k in ("tau", "segments", "reached", "competence", "dynamics",
                                                                        "competence_of_failures", "dynamics_of_failures")}
json.dump(out, open(f"{A}/hjepa_outcomes.json", "w"))
print({s: {c: {h: len(v) for h, v in cc.items()} for c, cc in ss.items()} for s, ss in out["outcomes"].items()})
