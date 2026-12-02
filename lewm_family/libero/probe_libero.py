import os, sys, json, time
os.environ.setdefault("MUJOCO_GL", "egl"); os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
import numpy as np, h5py
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
D = os.environ.get("LIBERO_DATA_DIR", ".") + "/libero_goal"
BDDL = os.path.join(get_libero_path("bddl_files"), "libero_goal")
print("bddl dir", BDDL, sorted(os.listdir(BDDL))[:3])
fs = sorted(f for f in os.listdir(D) if f.endswith(".hdf5"))
for fn in fs:
    with h5py.File(os.path.join(D, fn), "r") as f:
        print(fn[:50], f["data/demo_0/states"].shape, json.loads(f["data"].attrs["env_args"])["bddl_file"].split("/")[-1])
fn = fs[0]
f = h5py.File(os.path.join(D, fn), "r")
bddl_name = json.loads(f["data"].attrs["env_args"])["bddl_file"].split("/")[-1]
cands = [b for b in os.listdir(BDDL) if b.endswith(".bddl")]
print("bddl match?", bddl_name in cands, bddl_name)
bf = os.path.join(BDDL, bddl_name if bddl_name in cands else fn.replace("_demo.hdf5", ".bddl"))
t = time.time()
env = OffScreenRenderEnv(bddl_file_name=bf, camera_heights=224, camera_widths=224)
env.seed(0); env.reset()
print("env init", time.time() - t)
sim = env.sim
print("nq nv", sim.model.nq, sim.model.nv, "state len", len(sim.get_state().flatten()))
jn = [sim.model.joint_id2name(i) for i in range(sim.model.njnt)]
print("joints", jn)
bn = [sim.model.body_id2name(i) for i in range(sim.model.nbody)]
print("bodies", [b for b in bn if b and not b.startswith("robot0") and not b.startswith("gripper0")])
st = f["data/demo_0/states"][:]
obs = env.set_init_state(st[10])
img = obs["agentview_image"]
ref = f["data/demo_0/obs/agentview_rgb"][10]
print("img", img.shape, img.dtype, "ref", ref.shape)
np.save(os.path.join(os.environ.get("TMPDIR", "/tmp"), "libero_probe.npy"), np.stack([img, img[::-1]]))
import PIL.Image as I
r = np.asarray(I.fromarray(img[::-1]).resize((128, 128), I.BILINEAR)).astype(float)
r2 = np.asarray(I.fromarray(img).resize((128, 128), I.BILINEAR)).astype(float)
print("diff flipped", np.abs(r - ref).mean(), "unflipped", np.abs(r2 - ref).mean())
t = time.time()
for k in range(20):
    obs, rew, done, info = env.step(f["data/demo_0/actions"][10 + k])
print("20 steps", time.time() - t)
print("obs keys", list(obs.keys())[:30])
