"""Shared helpers for the agent-in-the-loop study on the official FourRoom H-JEPA (two levels).

Level 1: ViT encoder -> e1 (192-d), predictor over action blocks of 5 primitive 2-D actions (10-d, normalised).
Level 2: latent MLP encoder of e1 -> e2 (192-d), stride 2 (one level-2 step = 2 level-1 steps = 10 env steps),
         predictor over a 4-d latent macro-action (SequenceEncoder of the level-1 action embeddings).
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import numpy as np
import torch

ROOT = Path(os.environ.get("ROOT", os.environ.get("LAPA_RELEASED_ROOT", ".") + "/.." + ""))
AIL = Path(os.environ.get("AIL", str(ROOT / "ail")))
HOME = Path(os.environ.get("HJEPA_HOME", str(ROOT)))
RUNS = AIL / "runs"
CKPT = {42: ROOT / "ckpts/fourroom/fourroom_hjepa_l2/seed42/fourroom_hjepa_l2_object.ckpt",
        43: AIL / "dl/fourroom_hjepa_l2/seed43/fourroom_hjepa_l2_object.ckpt",
        44: AIL / "dl/fourroom_hjepa_l2/seed44/fourroom_hjepa_l2_object.ckpt"}
IMAGENET = dict(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


def ckpt_path(seed: int, model: str = "hjepa_l2", env: str = "fourroom") -> Path:
    """released checkpoint of <env>_<model>, seed; official layout under HJEPA_HOME/ckpts, else AIL/dl"""
    if env == "fourroom" and model == "hjepa_l2" and seed in CKPT and CKPT[seed].exists():
        return CKPT[seed]
    name = f"{env}_{model}"
    for base in (HOME / "ckpts" / env, AIL / "dl"):
        p = base / name / f"seed{seed}" / f"{name}_object.ckpt"
        if p.exists():
            return p
    raise FileNotFoundError(f"no checkpoint for {name} seed {seed}")


def load_hjepa(seed: int, l1: str | None = None, device="cuda", model: str = "hjepa_l2", env: str = "fourroom"):
    m = torch.load(ckpt_path(seed, model, env), map_location="cpu", weights_only=False)
    if l1:
        sd = torch.load(l1, map_location="cpu", weights_only=False)
        _, unexpected = m.get_level(1).load_state_dict(sd, strict=False)
        assert not unexpected, unexpected
    m = m.to(device).eval()
    m.interpolate_pos_encoding = True
    return m


ENV_IMG = {"fourroom": 224, "pusht": 224, "cube": 224, "ant": 64}
PROPRIO_ENVS = {"ant"}            # level-1 encoders that also take proprioception (qpos[2:] + qvel, z-scored)


def proprio_of(model, h5, o, idx):
    """normalised proprioception of rows o + idx of an HDF5 episode file (AntMaze: qpos[2:] concatenated with qvel)"""
    qp = h5["qpos"][o + idx.min():o + idx.max() + 1][idx - idx.min(), 2:]
    qv = h5["qvel"][o + idx.min():o + idx.max() + 1][idx - idx.min()]
    x = np.concatenate([qp, qv], -1).astype(np.float32)
    st = model.normalizer_artifact["stats"]["proprio"]
    mean = np.asarray(st["mean"], np.float32).reshape(-1)
    std = np.asarray(st["std"], np.float32).reshape(-1)
    return (x - mean) / std


def action_scaler(model):
    """mean/std of the 2-D action column from the checkpoint's own normalizer artifact"""
    col = model.normalizer_artifact["stats"]["action"]
    mean = np.asarray(col["mean"], np.float32).reshape(-1)
    std = np.asarray(col["std"], np.float32).reshape(-1)
    return mean, std


@torch.no_grad()
def encode_pixels(model, pix_uint8: np.ndarray, device="cuda", bs=256, img: int = 224, proprio=None) -> torch.Tensor:
    """(N, H, W, 3) uint8 -> e1 (N, D), with the evaluation preprocessing (ImageNet normalisation, img px);
    proprio: optional (N, P) float array, already normalised with the checkpoint's statistics"""
    l1 = model.get_level(1)
    mean = torch.tensor(IMAGENET["mean"], device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET["std"], device=device).view(1, 3, 1, 1)
    out = []
    for i in range(0, len(pix_uint8), bs):
        x = torch.as_tensor(pix_uint8[i:i + bs], device=device).permute(0, 3, 1, 2).float() / 255.0
        x = (x - mean) / std
        if x.shape[-1] != img:
            x = torch.nn.functional.interpolate(x, size=img, mode="bilinear", antialias=True)
        obs = {"pixels": x[:, None]}
        if proprio is not None:
            obs["proprio"] = torch.as_tensor(proprio[i:i + bs], device=device, dtype=torch.float32)[:, None]
        info = l1.encode(obs)
        out.append(info["embed_0"][:, 0].float())
    return torch.cat(out)


def l1_rollout(model, e1_0: torch.Tensor, blocks: torch.Tensor) -> torch.Tensor:
    """differentiable level-1 rollout (history 1): e1_0 (B, D), blocks (B, K, 10) -> (B, K+1, D)"""
    l1 = model.get_level(1)
    emb = [e1_0[:, None]]
    for k in range(blocks.shape[1]):
        a = l1.action_embed(blocks[:, k:k + 1])
        emb.append(l1.predict(emb[-1], a)[:, -1:])
    return torch.cat(emb, 1)


def to_level2(model, e1_seq: torch.Tensor) -> torch.Tensor:
    """encode a level-1 latent stream (B, T, D) with the level-2 encoder at its stride -> (B, ceil(T/2), D)"""
    l2 = model.get_level(2)
    return l2.encode({"embed_1": e1_seq}, key="embed_1", chunk_temporal_inputs=True)["embed_0"]


def fh_predict(model, e1_seq: torch.Tensor, blocks: torch.Tensor):
    """level-2 prediction for the macro action made of `blocks` (exactly as in training):
    e1_seq (B, 3, D) at t, t+5, t+10; blocks (B, 3, 10) (the last block is padding).
    Returns (e2 at t, f_H prediction for t+10, e2 at t+10)."""
    l1, l2 = model.get_level(1), model.get_level(2)
    act1 = l1.action_embed(blocks)
    out = l2.encode({"embed_1": e1_seq, "action": act1}, key="embed_1", chunk_temporal_inputs=True)
    e2 = out["embed_0"]                      # (B, 2, D): t, t+10
    pred = l2.predict(e2[:, :1], out["action_0"][:, :1])[:, -1]
    return e2[:, 0], pred, e2[:, 1]


def load_segments(run_dirs, require_sub=True):
    """concatenate the recorded segments of runs (list of dirs); returns dict of arrays + run index"""
    keys = ("e1_0", "e2_0", "sub", "pred2", "pred1", "act", "e1_1", "e2_1", "task", "t", "has_sub")
    acc = {k: [] for k in keys}
    acc["run"] = []
    for ri, d in enumerate(run_dirs):
        for f in sorted(glob.glob(str(Path(d) / "seg" / "task_*.npz"))):
            z = np.load(f)
            if len(z["task"]) == 0:
                continue
            for k in keys:
                acc[k].append(z[k])
            acc["run"].append(np.full(len(z["task"]), ri))
    out = {k: (np.concatenate(v) if v else np.zeros((0,))) for k, v in acc.items()}
    if require_sub and len(out["task"]):
        m = out["has_sub"].astype(bool)
        out = {k: v[m] for k, v in out.items()}
    return out


def load_segments3(run_dirs, dt=20):
    """level-3/level-2 interface of three-level runs (keys c3_* of ail_run_b.py): pair every solver call that handed a
    level-3 subgoal to level 2 with the call dt env steps (one level-3 step) later, whose observation is the landing.
    Returns e3_0, sub3, pred3 (NaN where the level-2 plan was shorter than one level-3 step), e3_1, task, t, run."""
    keys = ("e3_0", "sub3", "pred3", "e3_1", "task", "t", "run")
    acc = {k: [] for k in keys}
    for ri, d in enumerate(run_dirs):
        for f in sorted(glob.glob(str(Path(d) / "seg" / "task_*.npz"))):
            z = np.load(f)
            if "c3_t" not in z.files or len(z["c3_t"]) == 0:
                continue
            t, has = z["c3_t"], z["c3_has3"].astype(bool)
            pos = {int(v): i for i, v in enumerate(t)}
            i = np.array([k for k in range(len(t)) if has[k] and int(t[k]) + dt in pos], dtype=np.int64)
            if len(i) == 0:
                continue
            j = np.array([pos[int(t[k]) + dt] for k in i], dtype=np.int64)
            task = int(Path(f).stem.split("_")[1])
            acc["e3_0"].append(z["c3_e3"][i]); acc["sub3"].append(z["c3_sub3"][i]); acc["pred3"].append(z["c3_pred3"][i])
            acc["e3_1"].append(z["c3_e3"][j]); acc["task"].append(np.full(len(i), task)); acc["t"].append(t[i])
            acc["run"].append(np.full(len(i), ri))
    return {k: (np.concatenate(v) if v else np.zeros((0,))) for k, v in acc.items()}


def results(run_dir):
    p = Path(run_dir) / "results.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)
