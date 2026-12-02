"""Replace the server B runs of HWM-2 FourRoom X3_85 (phi, phidemo) with the server C rerun.
The server B runs of these two conditions are invalid (hardware fault on server B, confirmed by its administrator); the server C rerun uses the same code, task files, Phi models, checkpoints, solver seeds and budget.
Original server B data kept in data/rerun/fourroom_hwm_l2.original.json; raw server C results in data/rerun/raw.
Run after exporting the server B cells (src/export_cells.py)."""
import json, pathlib
HERE = pathlib.Path(__file__).resolve().parent
f = HERE / "data" / "released" / "fourroom_hwm_l2.json"
D = json.loads(f.read_text())
for c in ("phi", "phidemo"):
    for s in ("h42", "h43", "h44"):
        out = {}
        for k in range(4):
            for line in (HERE / "data" / "rerun" / "raw" / s / c / f"X3_85_0{k}" / "results.jsonl").open():
                j = json.loads(line)
                out[str(k * 25 + j["task"])] = int(bool(j["success"]))
        assert len(out) == 100
        D["outcomes"]["X3_85"][c][s] = out
f.write_text(json.dumps(D))
print({c: {s: sum(D["outcomes"]["X3_85"][c][s].values()) for s in ("h42", "h43", "h44")} for c in ("phi", "phidemo")})
