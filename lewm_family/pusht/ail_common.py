"""Shared paths, frozen LeWM loading and helpers for the agent-in-the-loop H-JEPA
PushT experiments.

Re-uses the audited helpers of the PushT correct-controller table
(``evaluate_pusht_table_v2``) so that the low-level controller keeps the exact
public LeWM semantics (ImageNet-normalise-then-resize, 5 primitive actions per
token, 5-token CEM horizon, terminal latent SSE, final elite-mean return).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  (registers the HDF5 compression filter)
import numpy as np
import torch

import os

ROOT = Path(os.environ.get("LAPA_ROOT", "."))
# LeWM code and Push-T assets (le-wm checkout with its evaluation code and assets/)
PUSHT_REPO = Path(os.environ.get("LEWM_REPO", str(ROOT / "external/pusht_correct_table")))
PUSHT_ASSETS = PUSHT_REPO / "assets"
# AIL_DOMAIN=cube / tworoom switches data/run roots so the same training/analysis scripts serve every domain
DOMAIN = os.environ.get("AIL_DOMAIN", "pusht")
DATA = ROOT / "data" / DOMAIN
RUNS = ROOT / "runs" / DOMAIN
if DOMAIN == "cube":
    HDF5 = Path(os.environ.get("AIL_HDF5", str(DATA / "extracted" / "cube_single_expert.h5")))
    HF_DIR = DATA / "hf_cube"
elif DOMAIN == "tworoom":
    HDF5 = Path(os.environ.get("AIL_HDF5", str(DATA / "raw" / "tworoom.h5")))
    HF_DIR = DATA / "hf_tworoom"
elif DOMAIN == "scene":     # ICML extension: OGBench Scene, LeWM trained by us (src/scene/train_lewm.py)
    HDF5 = Path(os.environ.get("AIL_HDF5", str(DATA / "scene_play.h5")))
    HF_DIR = Path(os.environ.get("AIL_HF_DIR", str(DATA / "hf_scene")))
elif DOMAIN == "libero":    # ICML extension: LIBERO-Goal (demos + noisy replays), LeWM trained by us
    HDF5 = Path(os.environ.get("AIL_HDF5", str(DATA / "libero_goal.h5")))
    HF_DIR = Path(os.environ.get("AIL_HF_DIR", str(DATA / "hf_libero")))
elif DOMAIN == "pointmaze": # ICML extension: OGBench PointMaze (medium), BFS-oracle data (src/maze), LeWM trained by us
    HDF5 = Path(os.environ.get("AIL_HDF5", str(DATA / "pointmaze.h5")))
    HF_DIR = Path(os.environ.get("AIL_HF_DIR", str(DATA / "hf_pointmaze")))
else:
    HDF5 = Path(os.environ.get("AIL_HDF5", str(PUSHT_ASSETS / "pusht_expert_train.h5")))
    HF_DIR = Path(os.environ.get("AIL_HF_DIR", str(PUSHT_ASSETS / "hf_pusht")))
LEWM_SRC = Path(os.environ.get("LEWM_SRC", str(PUSHT_REPO / "external/le-wm")))
EVAL_SRC = Path(os.environ.get("LEWM_EVAL_SRC", str(PUSHT_REPO / "src")))

if str(EVAL_SRC) not in sys.path:
    sys.path.insert(0, str(EVAL_SRC))
import evaluate_pusht_table_v2 as ev  # noqa: E402

def grouped_split(h5_path, seed: int = 789, train_fraction: float = 0.9):
    """LIBERO: split by source demonstration, so a held-out demonstration's noisy replays never reach training.
    Groups = (task, demo); the held-out groups are a seeded 10% of them; returns episode indices (train, eval)."""
    with h5py.File(h5_path, "r") as f:
        task, demo = f["ep_task"][:].astype(np.int64), f["ep_demo"][:].astype(np.int64)
    gid = task * 10_000 + demo
    groups = np.unique(gid)
    perm = np.random.default_rng(seed).permutation(len(groups))
    held = set(groups[perm[int(np.floor(train_fraction * len(groups))):]].tolist())
    ev_mask = np.array([g in held for g in gid])
    return np.nonzero(~ev_mask)[0].astype(np.int64), np.nonzero(ev_mask)[0].astype(np.int64)


if DOMAIN == "libero":      # every caller of ev.split_episodes (training, practice, evaluation) gets the grouped split
    _orig_split = ev.split_episodes

    def _libero_split(count, *, seed, train_fraction):
        tr, va = grouped_split(HDF5, seed=seed, train_fraction=train_fraction)
        assert len(tr) + len(va) == count, (len(tr), len(va), count)
        return tr, va

    ev.split_episodes = _libero_split

ACTION_BLOCK = ev.ACTION_BLOCK          # 5 primitive steps per action token
ACTION_DIM = {"cube": 5, "scene": 5, "libero": 7}.get(DOMAIN, ev.ACTION_DIM)   # PushT/TwoRoom 2, Cube/Scene 5, LIBERO 7
TOKEN_DIM = ACTION_BLOCK * ACTION_DIM                          # PushT 10, Cube 25
HORIZON_BLOCKS = ev.HORIZON_BLOCKS      # 5 tokens = 25 primitive steps per low-level plan
LATENT_DIM = 192
SPLIT_SEED = 789
TRAIN_FRACTION = 0.9


def load_world_model(device: torch.device, hf_dir: Path = HF_DIR) -> torch.nn.Module:
    wm = ev.build_world_model(Path(hf_dir), LEWM_SRC)
    wm = wm.to(device).eval()
    wm.requires_grad_(False)
    return wm


def episode_split(n_episodes: int) -> tuple[np.ndarray, np.ndarray]:
    return ev.split_episodes(n_episodes, seed=SPLIT_SEED, train_fraction=TRAIN_FRACTION)


def action_stats(h5: h5py.File | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Population action mean/scale (cached; identical to the public evaluator)."""
    cache = DATA / "action_stats.json"
    if cache.is_file():
        d = json.loads(cache.read_text())
        return torch.tensor(d["mean"], dtype=torch.float32), torch.tensor(d["scale"], dtype=torch.float32)
    own = h5 is None
    if own:
        h5 = h5py.File(HDF5, "r")
    try:
        if DOMAIN == "pusht":
            mean, scale = ev.population_action_stats(h5)       # audited public statistic
        else:                                                  # same formula, any action dim
            act = np.asarray(h5["action"][:], dtype=np.float64)
            act = act[np.isfinite(act).all(axis=1)]
            m = act.mean(axis=0)
            s = np.maximum(np.sqrt(np.mean((act - m) ** 2, axis=0)), 1e-12)
            mean, scale = torch.from_numpy(m.astype(np.float32)), torch.from_numpy(s.astype(np.float32))
    finally:
        if own:
            h5.close()
    DATA.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(json.dumps({"mean": mean.tolist(), "scale": scale.tolist()}))
    tmp.replace(cache)
    return mean, scale


@torch.inference_mode()
def encode_frames(wm: torch.nn.Module, images: np.ndarray, device: torch.device, batch: int = 256) -> torch.Tensor:
    """uint8 RGB frames (N,H,W,3) -> LeWM embeddings (N,192), public preprocessing."""
    out = []
    for i in range(0, len(images), batch):
        x = ev._preprocess_pixels(np.asarray(images[i:i + batch])[:, None], device)  # (B,1,3,224,224)
        out.append(wm.encode({"pixels": x})["emb"][:, 0])
    return torch.cat(out, 0)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1))
    tmp.replace(path)
