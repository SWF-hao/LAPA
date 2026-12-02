#!/usr/bin/env python3
"""Encode every PushT expert episode at action-token boundaries (every 5 steps)
with the frozen LeWM encoder.

Per latent i of an episode (step s = 5*i) we store:
  z[i]      LeWM embedding of the archived pixel at step s (float16)
  state[i]  simulator state at step s (agent xy, block xy, angle, agent vel)
  tok[i]    standardised action token for steps s..s+4 (valid iff latent i+1 exists)
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch

from ail_common import ACTION_BLOCK, HDF5, TOKEN_DIM, action_stats, encode_frames, load_world_model


def episode_index(h5):
    """(lengths, offsets) per episode; PushT stores them, swm HDF5 exports store per-row episode ids."""
    if "ep_len" in h5 and "ep_offset" in h5:
        return h5["ep_len"][:].astype(np.int64), h5["ep_offset"][:].astype(np.int64)
    col = "episode_idx" if "episode_idx" in h5 else "ep_idx"
    ep = h5[col][:]
    change = np.nonzero(np.diff(ep) != 0)[0] + 1
    offsets = np.concatenate([[0], change]).astype(np.int64)
    lengths = np.diff(np.concatenate([offsets, [len(ep)]])).astype(np.int64)
    return lengths, offsets


def state_rows(h5, rows):
    for key in ("state", "qpos"):
        if key in h5:
            return np.asarray(h5[key][rows[0]:rows[-1] + 1], np.float32)[rows - rows[0]]
    return np.zeros((len(rows), 1), np.float32)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--nshards", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=0, help="debug: only first N episodes of the shard")
    a = p.parse_args()

    dev = torch.device("cuda")
    wm = load_world_model(dev)
    t0 = time.time()
    with h5py.File(HDF5, "r") as h5:
        mean, scale = action_stats(h5)
        mean_np, scale_np = mean.numpy(), scale.numpy()
        L, O = episode_index(h5)
        eps = np.arange(len(L))[a.shard::a.nshards]
        if a.limit:
            eps = eps[: a.limit]
        Z, EP, ST, S, TOK, TM = [], [], [], [], [], []
        for k, e in enumerate(eps):
            l, o = int(L[e]), int(O[e])
            steps = np.arange(0, l, ACTION_BLOCK)
            pix = h5["pixels"][o:o + l]
            st = state_rows(h5, o + steps)
            act = h5["action"][o:o + l]
            n = len(steps)
            tok = np.zeros((n, TOKEN_DIM), np.float32)
            tm = np.zeros(n, bool)
            for j, s in enumerate(steps):
                if s + ACTION_BLOCK < l:  # the next token-boundary latent exists
                    tok[j] = ((act[s:s + ACTION_BLOCK] - mean_np) / scale_np).reshape(-1)
                    tm[j] = True
            z = encode_frames(wm, pix[steps], dev).float().cpu().numpy().astype(np.float16)
            Z.append(z); EP.append(np.full(n, e, np.int32)); S.append(steps.astype(np.int32))
            ST.append(st.astype(np.float32)); TOK.append(tok); TM.append(tm)
            if k % 200 == 0:
                print(f"shard {a.shard}: {k}/{len(eps)} episodes, {time.time() - t0:.0f}s", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(".tmp.npz")
    np.savez(tmp, z=np.concatenate(Z), ep=np.concatenate(EP), step=np.concatenate(S),
             state=np.concatenate(ST), tok=np.concatenate(TOK), tokmask=np.concatenate(TM))
    tmp.replace(a.out)
    print(f"DONE shard {a.shard}: {sum(len(x) for x in Z)} latents in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
