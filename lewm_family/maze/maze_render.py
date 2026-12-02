"""Observation renderers for the PointMaze held-out domain (render-only patches; physics are untouched).

global  : OGBench's pixel-mode view - fixed top-down camera over the whole maze, agent sphere of radius 0.7.
bigball : the same view with the agent drawn at radius BIG_R (its collision geometry stays 0.7).
follow  : OGBench's position-coded floor (texel colour R <- row, G <- column, B = 128, stretched once over the whole
          floor, exactly OGBench's pixel-mode recipe) seen by a top-down camera centred on the agent at distance
          FOLLOW_D (a ~3x3-cell window), so every pixel moves smoothly with the agent's position.
setup_render(env, mode) must be called after the env is constructed (and again after any model recompilation)."""
import mujoco
import numpy as np

BIG_R = 2.0
FOLLOW_D = 15.0
MODES = ("global", "bigball", "follow")


def _floor_gradient(u):
    m = u.model
    tid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TEXTURE, "grid")
    h, w, adr = int(m.tex_height[tid]), int(m.tex_width[tid]), int(m.tex_adr[tid])
    attr = "tex_rgb" if hasattr(m, "tex_rgb") else "tex_data"
    tex = getattr(m, attr)[adr: adr + 3 * h * w].reshape(h, w, 3)
    xs = (np.arange(h) / h * 192).astype(np.uint8)
    ys = (np.arange(w) / w * 192).astype(np.uint8)
    tex[:, :, 0] = xs[:, None]
    tex[:, :, 1] = ys[None, :]
    tex[:, :, 2] = 128
    mid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, "grid")
    m.mat_texuniform[mid] = 0
    m.mat_texrepeat[mid] = (1.0, 1.0)


def setup_render(env, mode: str):
    assert mode in MODES, mode
    u = env.unwrapped
    base = type(u).render
    if mode == "global":
        u.__dict__.pop("render", None)
        return
    if mode == "bigball":
        gid = mujoco.mj_name2id(u.model, mujoco.mjtObj.mjOBJ_GEOM, "pointbody")

        def render():
            m = u.model
            r0, rb = float(m.geom_size[gid, 0]), float(m.geom_rbound[gid])
            m.geom_size[gid, 0], m.geom_rbound[gid] = BIG_R, BIG_R
            try:
                return base(u)
            finally:
                m.geom_size[gid, 0], m.geom_rbound[gid] = r0, rb
    else:
        _floor_gradient(u)
        u.__dict__.pop("render", None)
        u.initialize_renderer()                      # re-upload the floor texture

        def render():
            cam = u.custom_camera
            xy = u.get_xy()
            cam.lookat[0], cam.lookat[1] = float(xy[0]), float(xy[1])
            cam.distance = FOLLOW_D
            return base(u)
    u.render = render
    u.render()
