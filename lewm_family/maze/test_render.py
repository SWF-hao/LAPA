import sys, time, torch, numpy as np
from PIL import Image
from pldm_envs.diverse_maze import ant_draw, maze_draw
from pldm_envs.diverse_maze.transforms import select_transforms
D = sys.argv[1]
cfg = torch.load(D + "/metadata.pt")
print({k: v for k, v in cfg.items() if isinstance(v, (int, float, str, tuple, list)) and len(str(v)) < 80})
sp = torch.load(D + "/data.p")
maps = torch.load(D + "/train_maps.pt") if "diverse" in cfg["env"] else None
m = sp[0]["map_idx"]
print("splits", len(sp), "len0", len(sp[0]["observations"]), "map", m, "keys", list(sp[0].keys()))
env = ant_draw.load_environment(name="%s_%s" % (cfg["env"], m), map_key=maps[m])
dr = maze_draw.create_drawer(env, env.name)
t = time.time()
for i in range(20):
    img = dr.render_state(sp[0]["observations"][i])
img = img[0] if isinstance(img, tuple) else img
out = np.asarray(select_transforms(cfg["env"])(Image.fromarray(np.uint8(img))))
print("render", img.shape, img.dtype, float(img.mean()), "->", out.shape, "sec/frame", (time.time() - t) / 20)
Image.fromarray(out).save(sys.argv[2])
print("RENDER_TEST_OK")
