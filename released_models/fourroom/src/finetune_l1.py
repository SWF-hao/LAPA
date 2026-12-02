#!/usr/bin/env python3
"""Low-level adaptation for the official H-JEPA: fine-tune the level-1 predictor and action embedder (encoders frozen)
on executed segments, mixed 50/50 with demonstrator replay windows to avoid forgetting (as in the paper).
Objective = the planner's own use of the model: level-1 latent error after rolling out the 2 executed action blocks
from the segment's start latent. --source demo trains on demonstrator windows only (control)."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from hj_common import l1_rollout, load_hjepa, load_segments, write_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-seed", type=int, required=True)
    ap.add_argument("--model", default="hjepa_l2")
    ap.add_argument("--env", default="fourroom")
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--demo", required=True, help="demo_pairs.py npz: replay windows (and the data of --source demo)")
    ap.add_argument("--source", choices=["agent", "demo"], default="agent")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--agent-frac", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    m = load_hjepa(a.model_seed, model=a.model, env=a.env)
    l1 = m.get_level(1)
    l1.requires_grad_(False)
    for mod in (l1.predictor, l1.action_embed):
        mod.requires_grad_(True)
    m.eval()
    d = np.load(a.demo)
    D0, DA, D1 = (torch.tensor(d[k], dtype=torch.float32, device=dev) for k in ("e1_0", "act", "e1_1"))
    if a.source == "agent":
        s = load_segments(a.runs, require_sub=False)
        A0, AA, A1 = (torch.tensor(s[k], dtype=torch.float32, device=dev) for k in ("e1_0", "act", "e1_1"))
        nd = len(D0)
    else:   # demonstrator-only control: half of the windows play the role of the "agent" data
        half = len(D0) // 2
        A0, AA, A1 = D0[:half], DA[:half], D1[:half]
        D0, DA, D1 = D0[half:], DA[half:], D1[half:]
        nd = len(D0)
    params = [p for mod in (l1.predictor, l1.action_embed) for p in mod.parameters()]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    na = int(a.batch * a.agent_frac)
    stride = int(m.get_level(2).temporal_stride)          # level-1 action blocks per segment
    bdim = DA.shape[1] // stride
    log, t0 = [], time.time()
    for step in range(1, a.steps + 1):
        ia = torch.randint(0, len(A0), (na,), device=dev)
        idd = torch.randint(0, nd, (a.batch - na,), device=dev)
        z0 = torch.cat([A0[ia], D0[idd]])
        blk = torch.cat([AA[ia], DA[idd]]).view(-1, stride, bdim)
        tgt = torch.cat([A1[ia], D1[idd]])
        pred = l1_rollout(m, z0, blk)[:, stride]
        err = (pred - tgt).pow(2).sum(-1)
        loss = err.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 500 == 0 or step == 1:
            rec = dict(step=step, loss=loss.item(), agent_err=err[:na].mean().item(), demo_err=err[na:].mean().item(),
                       sec=time.time() - t0)
            log.append(rec)
            print(rec, flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sd = {k: v for k, v in l1.state_dict().items() if k.startswith(("predictor.", "action_embed."))}
    torch.save(sd, out / "level1.pt")
    write_json(out / "report.json", dict(args=vars(a), n_agent=int(len(A0)), log=log))
    print("L1FT_DONE", out, flush=True)


if __name__ == "__main__":
    main()
