#!/usr/bin/env python3
"""Landing model Phi for the official H-JEPA (level-2 latent): (e2_0, subgoal) -> e2 actually reached 10 steps later.
Same model and training as the paper's Phi (residual MLP ensemble, 5 bootstrap members, 6k AdamW steps, batch 512,
hindsight pairs), trained either on the agent's own recorded segments (--runs) or on demonstrator transitions
(--demo: target = the level-2 prediction for the demonstrator's own macro action)."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from hj_common import load_segments, load_segments3, write_json  # noqa: E402
from phi_model import PhiEnsemble  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--demo", default=None, help="demo_pairs.py npz (control)")
    ap.add_argument("--n-demo", type=int, default=100000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--no-hindsight", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--xeval-runs", nargs="*", default=[])
    ap.add_argument("--level", type=int, default=2, help="2: level-2/level-1 interface; 3: level-3/level-2 (3-level runs)")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device("cuda")
    if a.demo:
        d = np.load(a.demo)
        n = min(a.n_demo, len(d["t"]))
        z0, zt, zr, grp = d["e2_0"][:n], d["fh"][:n], d["e2_1"][:n], d["ep"][:n].astype(np.int64)
    elif a.level == 3:
        s = load_segments3(a.runs)
        z0, zt, zr = s["e3_0"], s["sub3"], s["e3_1"]
        grp = s["run"].astype(np.int64) * 100000 + s["task"].astype(np.int64)
    else:
        s = load_segments(a.runs)
        z0, zt, zr = s["e2_0"], s["sub"], s["e2_1"]
        grp = s["run"].astype(np.int64) * 100000 + s["task"].astype(np.int64)
    src = np.zeros(len(z0), int)
    if not a.no_hindsight:   # had the agent aimed exactly where it landed, it would (approximately) land there
        z0, zt, zr = np.concatenate([z0, z0]), np.concatenate([zt, zr]), np.concatenate([zr, zr])
        src, grp = np.concatenate([src, np.ones_like(src)]), np.concatenate([grp, grp])
    groups = np.unique(grp)
    vg = rng.choice(groups, size=max(1, len(groups) // 10), replace=False)
    in_val = np.isin(grp, vg)
    tr, va = np.nonzero(~in_val)[0], np.nonzero(in_val & (src == 0))[0]
    Z0, ZT, ZR = (torch.tensor(x, dtype=torch.float32, device=dev) for x in (z0, zt, zr))
    model = PhiEnsemble(n=a.members, z_dim=Z0.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    boots = [torch.tensor(rng.choice(tr, size=len(tr), replace=True), device=dev) for _ in range(a.members)]
    t0 = time.time()
    for step in range(1, a.steps + 1):
        loss = 0.0
        for mi, b in enumerate(boots):
            i = b[torch.randint(0, len(b), (512,), device=dev)]
            loss = loss + (model.members[mi](Z0[i], ZT[i]) - ZR[i]).pow(2).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    with torch.no_grad():
        vi = torch.tensor(va, device=dev)
        pred, _ = model.land(Z0[vi], ZT[vi])
        err = (pred - ZR[vi]).pow(2).sum(-1)
        err_sub = (ZT[vi] - ZR[vi]).pow(2).sum(-1)
        err_stay = (Z0[vi] - ZR[vi]).pow(2).sum(-1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.config, "state_dict": model.state_dict(), "args": vars(a)}, out / "phi.pt")
    rep = dict(args=vars(a), n_pairs=int(len(z0)), n_val=int(len(va)), val_err_phi=float(err.mean()),
               val_err_subgoal=float(err_sub.mean()), val_err_stay=float(err_stay.mean()), sec=time.time() - t0)
    if a.xeval_runs:
        assert a.level == 2, "--xeval-runs: level 2 only"
        x = load_segments(a.xeval_runs)
        with torch.no_grad():
            X0, XT, XR = (torch.tensor(x[k], dtype=torch.float32, device=dev) for k in ("e2_0", "sub", "e2_1"))
            pr = torch.cat([model.land(X0[i:i + 4096], XT[i:i + 4096])[0] for i in range(0, len(X0), 4096)])
        rep.update(xeval_n=int(len(X0)), xeval_err_phi=float((pr - XR).pow(2).sum(-1).mean()),
                   xeval_err_subgoal=float((XT - XR).pow(2).sum(-1).mean()),
                   xeval_err_stay=float((X0 - XR).pow(2).sum(-1).mean()))
    write_json(out / "report.json", rep)
    print("PHI_DONE", json.dumps({k: v for k, v in rep.items() if k != "args"}), flush=True)


if __name__ == "__main__":
    main()
