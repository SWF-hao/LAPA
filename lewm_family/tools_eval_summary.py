import json, glob, csv, sys, os
W = os.environ.get("LAPA_ROOT", ".") + "/runs"
out = csv.writer(open(f"{W}/eval_summary.csv", "w", newline=""))
out.writerow(["domain", "run", "success_rate", "n_episodes"])
for f in sorted(glob.glob(f"{W}/*/eval/*/result.json")):
    dom, _, run = f[len(W) + 1:].split("/")[:3]
    try:
        s = json.load(open(f))["summary"]
        out.writerow([dom, run, round(s["success_rate"], 4), s.get("n", s.get("episodes", ""))])
    except Exception as e:
        print("skip", f, e, file=sys.stderr)
