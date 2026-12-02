import json, glob, os, collections
A=os.environ.get("LAPA_RELEASED_ROOT", ".") + "/runs"
res=collections.defaultdict(dict)  # (h,cond) -> {(set,shard,task): success}
for f in glob.glob(f"{A}/h*/*/*/results.jsonl"):
    p=f.split("/"); h,cond,run=p[-4],p[-3],p[-2]; s,k=run.split("_")
    for l in open(f):
        r=json.loads(l); res[(h,cond)][(s,k,r["task"])]=bool(r["success"])
for h in ("h42","h43","h44"):
    base=res.get((h,"hier"),{})
    for cond in sorted({c for hh,c in res if hh==h}):
        d=res[(h,cond)]
        for s in ("E75","E100","P75","P100"):
            ks=[k for k in d if k[0]==s]
            if not ks: continue
            line=f"{h} {cond:8s} {s:5s} n={len(ks):3d} succ={sum(d[k] for k in ks)/len(ks):.2f}"
            if cond not in ("hier","r0","r0x","r1") :
                pk=[k for k in ks if k in base]
                if pk:
                    b=sum(base[k] for k in pk); c=sum(d[k] for k in pk)
                    w=sum(d[k] and not base[k] for k in pk); l=sum(base[k] and not d[k] for k in pk)
                    line+=f" | paired n={len(pk)} hier {b/len(pk):.2f} -> {c/len(pk):.2f}  (+{w}/-{l})"
            print(line)
