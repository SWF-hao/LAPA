#!/usr/bin/env python3
"""Render an HWM/PLDM diverse-maze dataset straight into images.npy.

Equivalent to render_data.py (+PNG) followed by postprocess_images.py, but
without writing millions of PNG files to the network filesystem: every
observation is rendered with the same drawer, passed through the same
select_transforms(config['env']) pipeline and written at index
cum_len(previous splits) + t, the order used by the PLDM D4RL dataset."""
from __future__ import annotations

import argparse
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def _work(job):
    data_path, split_ids, out_path, offsets = job
    from pldm_envs.diverse_maze import ant_draw, maze_draw
    from pldm_envs.diverse_maze.transforms import select_transforms

    config = torch.load(Path(data_path) / "metadata.pt")
    splits = torch.load(Path(data_path) / "data.p")
    maps = torch.load(Path(data_path) / "train_maps.pt") if "diverse" in config["env"] else None
    tf = select_transforms(config["env"])
    mm = np.load(out_path, mmap_mode="r+")
    drawers = {}
    for si in split_ids:
        sp = splits[si]
        key = sp["map_idx"] if maps is not None else -1
        if key not in drawers:
            if maps is not None:
                env = ant_draw.load_environment(name=f"{config['env']}_{key}", map_key=maps[key])
            else:
                env = ant_draw.load_environment(config["env"])
            drawers[key] = maze_draw.create_drawer(env, env.name)
        dr = drawers[key]
        for t, obs in enumerate(sp["observations"]):
            img = dr.render_state(obs)
            if isinstance(img, tuple):
                img = img[0]
            mm[offsets[si] + t] = np.asarray(tf(Image.fromarray(np.uint8(img))), dtype=np.uint8)
    mm.flush()
    return len(split_ids)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", required=True)
    p.add_argument("--workers", type=int, default=64)
    p.add_argument("--limit", type=int, default=0, help="debug: only the first N splits")
    a = p.parse_args()
    data_path = Path(a.data_path)
    config = torch.load(data_path / "metadata.pt")
    splits = torch.load(data_path / "data.p")
    n = len(splits) if not a.limit else a.limit
    lengths = np.array([len(s["observations"]) for s in splits[:n]])
    offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    h, w, c = config["img_size"]
    out = data_path / ("images.npy" if not a.limit else "images_debug.npy")
    tmp = out.with_suffix(".partial.npy")
    mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(int(lengths.sum()), h, w, c))
    del mm
    ids = np.arange(n)
    chunks = [ids[i::a.workers] for i in range(a.workers) if len(ids[i::a.workers])]
    t0 = time.time()
    print(f"{n} splits, {lengths.sum()} frames, img {h}x{w}x{c}, {len(chunks)} workers", flush=True)
    with get_context("spawn").Pool(len(chunks)) as pool:
        done = 0
        for k in pool.imap_unordered(_work, [(str(data_path), list(ch), str(tmp), offsets) for ch in chunks]):
            done += k
            print(f"rendered {done}/{n} splits ({time.time() - t0:.0f}s)", flush=True)
    os.replace(tmp, out)
    print("RENDER_DONE", out, flush=True)


if __name__ == "__main__":
    main()
