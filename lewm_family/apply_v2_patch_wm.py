#!/usr/bin/env python3
"""v2 tree on server C only: load LeWM checkpoints written on server A (transformers < 5: ViTModel keys
encoder.encoder.layer.N.attention.attention.query ...) into this environment's ViT (transformers 5: encoder.layers.N.attention.q_proj ...).
A pure rename of 16 tensors per layer; check_wm.py verifies that archived frames encode to the latents stored by v1.
Usage: python3 apply_v2_patch_wm.py <src/pusht dir>"""
import sys
from pathlib import Path

p = Path(sys.argv[1]) / "ail_common.py"
s = p.read_text()
old = """def load_world_model(device: torch.device, hf_dir: Path = HF_DIR) -> torch.nn.Module:
    wm = ev.build_world_model(Path(hf_dir), LEWM_SRC)
"""
new = '''_OLD_VIT = (("attention.attention.query.", "attention.q_proj."), ("attention.attention.key.", "attention.k_proj."),
            ("attention.attention.value.", "attention.v_proj."), ("attention.output.dense.", "attention.o_proj."),
            ("intermediate.dense.", "mlp.fc1."), ("output.dense.", "mlp.fc2."))


def _build_wm_any_vit(hf_dir: Path) -> torch.nn.Module:
    """ev.build_world_model, plus a rename of ViT keys written by transformers < 5 (encoder.encoder.layer.N.*) when the
    installed transformers uses the new layout (encoder.layers.N.*); the load itself stays strict."""
    import re
    from hydra.utils import instantiate
    if str(LEWM_SRC) not in sys.path:
        sys.path.insert(0, str(LEWM_SRC))
    cfg = json.loads((hf_dir / "config.json").read_text())
    model = instantiate(cfg.get("model", cfg))
    raw = torch.load(hf_dir / "weights.pt", map_location="cpu", weights_only=False)
    state = ev._strip_prefix(ev._strip_prefix(ev._unwrap_state_dict(raw), "module."), "_orig_mod.")
    want = set(model.state_dict())
    if any(k.startswith("encoder.encoder.layer.") for k in state) and any(k.startswith("encoder.layers.") for k in want):
        out = {}
        for k, v in state.items():
            m = re.match(r"encoder\\.encoder\\.layer\\.(\\d+)\\.(.+)$", k)
            if m:
                tail = m.group(2)
                for a, b in _OLD_VIT:
                    if tail.startswith(a):
                        tail = b + tail[len(a):]
                        break
                k = f"encoder.layers.{m.group(1)}.{tail}"
            out[k] = v
        state = out
    model.load_state_dict(state, strict=True)
    return model


def load_world_model(device: torch.device, hf_dir: Path = HF_DIR) -> torch.nn.Module:
    wm = _build_wm_any_vit(Path(hf_dir))
'''
assert s.count(old) == 1
p.write_text(s.replace(old, new))
print("world-model loader patched")
