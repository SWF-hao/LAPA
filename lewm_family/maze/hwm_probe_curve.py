#!/usr/bin/env python3
"""Per-horizon location error of the OFFICIAL HWM high level on held-out offline data (the demonstrator reference).

Runs the official evaluator in probing-only mode (planning disabled) with the SAME location prober that decoded the
planner's subgoals in the official planning run, and records the per-timestep curves that the official Logger only
sends to wandb (disabled here). Entry t of "finetune_pred_val_l2_0_l2_locations_loss" is the unnormalized squared
location error of the L2 prediction t macro steps ahead (t = 0: prober on the encoding itself).
Run from HWM_PLDM/pldm:  python hwm_probe_curve.py <out.json> --config ... --values ...
"""
import os
import json
import sys

sys.path.insert(0, os.environ.get("LAPA_ROOT", ".") + "/external/HWM_PLDM")
sys.path.insert(0, os.environ.get("LAPA_ROOT", ".") + "/external/HWM_PLDM/pldm")

from pldm import logger as pldm_logger  # noqa: E402

OUT = sys.argv.pop(1)
CURVES = {}


def capture_line(self, data, plot_name):
    CURVES[plot_name] = [[float(x), float(y)] for x, y in data]
    json.dump(CURVES, open(OUT, "w"), indent=1)


def capture_multi(self, xs, ys, plot_name, *args, **kwargs):
    CURVES[plot_name] = {"xs": [float(x) for x in xs], "ys": [[float(v) for v in y] for y in ys]}
    json.dump(CURVES, open(OUT, "w"), indent=1)


pldm_logger.Logger.log_line_plot = capture_line
pldm_logger.Logger.log_multiline_plot = capture_multi

import train  # noqa: E402

cfg = train.TrainConfig.parse_from_command_line()
train.main(cfg)
json.dump(CURVES, open(OUT, "w"), indent=1)
print("CURVES", sorted(CURVES), flush=True)
