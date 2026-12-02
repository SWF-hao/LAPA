"""VISUALIZATION ONLY (never feeds a table or a number of the paper): re-run held-out Cube / Scene tasks on server C with
the evaluation's protocol (task row from the study's records, fresh environment, the evaluation's seeding, planner
settings and models) and record the frame after every segment. Writes only under $LAPA_VIZ_ROOT/out.
Usage: rerun_show.py <dom> <spec json> <out npz>; spec = {name: {method, row, ep, st, G, es, idx}}"""
import json, os, sys
dom = sys.argv[1]
H = os.path.expanduser(os.environ.get("LAPA_VIZ_ROOT", "."))
os.environ["AIL_DOMAIN"] = dom
os.environ["AIL_ROOT"] = os.environ.get("LAPA_ROOT", ".") if dom == "cube" else f"{H}/root"
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.environ.get("LAPA_ROOT", ".") + "/src/pusht")
from pathlib import Path
import numpy as np, torch
from ail_common import action_stats, load_world_model
from hl_model import load_high_level
from hplan import run_episode
from phi_model import load_phi
from kappa_model import load_kappa

M = Path(H) / "models" / dom
METHODS = {   # high-level seed 0; paths are copies of the study's model files (server A runs/<dom>/...)
    "flat": dict(mode="flat"),
    "hier": dict(mode="hier", hl="hl_k5_u8_m3"),
    "kappa": dict(mode="hier", hl="hl_k5_u8_m3", kappa="h0_kappa_r0", kappa_weight=0.3),
    "relabel": dict(mode="hier", hl="h0_hlRelabel_r0"),
    "phidemo": dict(mode="hier", hl="hl_k5_u8_m3", phi="phiExp_n100k" if dom == "cube" else "h0_phiExp_n100k"),
    "r1": dict(mode="hier", hl="hl_k5_u8_m3", wm_dir="l1ft_r0" if dom == "cube" else "h0_l1ft_r0"),
}
dev = torch.device("cuda")
spec = json.loads(Path(sys.argv[2]).read_text())
mean, scale = action_stats()
if dom == "cube":
    import h5py, hdf5plugin  # noqa: F401
    from ail_common import HDF5
    from run_eval_cube import LOW, resolve_keys, cube_inverse as inverse_fn, make_step_fn
    from stable_worldmodel.envs.ogbench import CubeEnv
    h5 = h5py.File(HDF5, "r"); keys = resolve_keys(h5)
else:
    from run_eval_scene import LOW, inverse as inverse_fn, make_step_fn
    from stable_worldmodel.envs.ogbench.scene_env import SceneEnv
    TD = np.load(Path(H) / "inputs" / "scene_tasks.npz")
wms = {}
arrs, rep = {}, {}
for name, t in spec.items():
    cfg = METHODS[t["method"]]
    key = cfg.get("wm_dir")
    if key not in wms:
        wms[key] = load_world_model(dev) if key is None else load_world_model(dev, M / "l1ft" / key)
    wm = wms[key]
    hl = load_high_level(M / "hl" / cfg["hl"] / "hl_final.pt", dev) if cfg["mode"] == "hier" else None
    phi = load_phi(M / "phi" / cfg["phi"] / "phi.pt", dev) if "phi" in cfg else None
    kappa = load_kappa(M / "kappa" / cfg["kappa"] / "kappa.pt", dev) if "kappa" in cfg else None
    G, es, idx, row = t["G"], t["es"], t["idx"], t["row"]
    seed = int(es) * 1_000_000 + int(idx)
    torch.manual_seed(seed); np.random.seed(seed % (2 ** 32)); torch.cuda.manual_seed_all(seed)
    if dom == "cube":
        env = CubeEnv(env_type="single", ob_type="states", multiview=False, height=224, width=224,
                      terminate_at_goal=True, visualize_info=False)
        env.reset(seed=es + idx)
        env.set_state(qpos=np.asarray(h5[keys["qpos"]][row], np.float64), qvel=np.asarray(h5[keys["qvel"]][row], np.float64))
        env.set_target_pos(cube_id=0, target_pos=np.asarray(h5[keys["block_pos"]][row + G], np.float64),
                           target_quat=np.asarray(h5[keys["block_quat"]][row + G], np.float64))
        init_img = np.asarray(h5["pixels"][row], np.uint8); goal_img = np.asarray(h5["pixels"][row + G], np.uint8)
    else:
        k = f"r{row}"
        env = SceneEnv(env_type="scene", ob_type="states", height=224, width=224, terminate_at_goal=True,
                       visualize_info=False)
        env.reset(seed=es + idx)
        b0 = TD[f"{k}__buttons"].astype(int)
        env.unwrapped.set_state(qpos=TD[f"{k}__qpos"], qvel=TD[f"{k}__qvel"], button_state_0=int(b0[0]),
                                button_state_1=int(b0[1]))
        u = env.unwrapped
        u.set_cube_target_pos(0, TD[f"{k}__g_block_pos"], TD[f"{k}__g_block_quat"])
        bg = TD[f"{k}__g_buttons"].astype(int)
        for j in range(len(bg)):
            u.set_target_button_state(j, int(bg[j]))
        u.set_target_drawer_pos(float(TD[f"{k}__g_drawer"].reshape(-1)[0]))
        u.set_target_window_pos(float(TD[f"{k}__g_window"].reshape(-1)[0]))
        init_img = TD[f"{k}__pix"]; goal_img = TD[f"{k}__g_pix"]
    frames = []
    orig_render = env.render

    def render_and_keep():
        im = np.asarray(orig_render(), np.uint8); frames.append(im); return im
    env.render = render_and_keep
    res, lat = run_episode(env, wm, hl, mode=cfg["mode"], init_image=init_img, goal_image=goal_img, budget=2 * G,
                           action_mean=mean, action_scale=scale, device=dev,
                           low_cfg=LOW["full"] | dict(token_dim=int(mean.numel()) * 5),
                           high_cfg=dict(M=6, samples=1000, iters=20, elites=50), phi=phi, kappa=kappa,
                           kappa_weight=cfg.get("kappa_weight", 0.0), step_fn=make_step_fn(), inverse_fn=inverse_fn)
    arrs[f"{name}__frames"] = np.stack(frames); arrs[f"{name}__start"] = init_img; arrs[f"{name}__goal"] = goal_img
    arrs[f"{name}__z"] = np.stack([l for l, _ in lat]); arrs[f"{name}__plans"] = np.stack([q for _, q in lat])
    rep[name] = dict(t, success=res["success"], steps=res["steps"], segments=res["segments"], n_frames=len(frames))
    print(name, t["method"], "success", res["success"], "steps", res["steps"], "frames", len(frames), flush=True)
    np.savez_compressed(Path(H) / "out" / sys.argv[3], report=np.frombuffer(json.dumps(rep).encode(), np.uint8), **arrs)
os._exit(0)
