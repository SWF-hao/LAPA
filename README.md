<div align="center">

# Plan Where You Land

### Closed-Loop Adaptation for Hierarchical World Models

Jinhao Li<sup>1,2,\*</sup>, Xinche Zhang<sup>2,\*</sup>, Shanghong Xie<sup>2,3,\*</sup>, Annan Wang<sup>1</sup>, Zirong Ma<sup>1</sup>, Zhiyuan Ma<sup>2</sup>, Yixuan Liu<sup>2</sup>, Zhongye Xia<sup>2</sup>, Tianlin Huo<sup>2,†</sup>, Sen Song<sup>2,†</sup>, Xueqiao Han<sup>1,†</sup>

<sup>1</sup>Shenyuan Robotics &nbsp;·&nbsp; <sup>2</sup>Tsinghua University &nbsp;·&nbsp; <sup>3</sup>Peking University<br>
<sup>\*</sup>Equal contribution &nbsp;·&nbsp; <sup>†</sup>Corresponding author

[![arXiv](https://img.shields.io/badge/arXiv-2612.04158-b31b1b?style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.04158)
[![License](https://img.shields.io/badge/License-Apache%202.0-1f77b4?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)](#setup)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](#setup)
[![Domains](https://img.shields.io/badge/Domains-7-2ca02c?style=flat-square)](#domains)
[![Hierarchies](https://img.shields.io/badge/Hierarchies-LeWM%20%7C%20H--JEPA%20%7C%20HWM-ff7f0e?style=flat-square)](#repository-layout)

<img src="assets/headline.png" width="92%" alt="A few hundred practice episodes beat 100k demonstrator transitions">

**A few hundred practice episodes beat 100k demonstrator transitions.**
The same landing model Φ lowers success when it is trained on demonstrations and raises it by 15 points when it is trained on the agent's own practice; two rounds of LAPA raise it by 25.

</div>

---

## Highlights

- 🎯 **The competence gap.** A hierarchy trained offline learns where the *demonstrator* goes, not where the agent's own low-level planner lands. Offline data cannot reveal the difference once the agent leaves the demonstrations' support.
- 🛬 **Landing-aware planning.** A landing model Φ of "world plus my own controller", learned from a few hundred practice episodes, lets the high level plan by where the agent will actually land.
- 🔀 **Failure attribution.** The planned miss *p* is compared with the model error *e*; both come for free from the low-level planner. Each failure is routed to the level that should learn from it.
- 📈 **General.** Two families of hierarchies (HWM-style on LeWM; released H-JEPA and HWM checkpoints), two or three levels, sampling- and gradient-based planners, seven domains: LAPA improves on the offline hierarchy in seventeen hierarchy–task combinations, by 6 to 52 points within two rounds.
- 🔁 **Reproduced.** An independent rebuild of all five LeWM domains reproduces the gains, +14.9 points on average, including PointMaze from 9% to 59%.

## Method

<p align="center"><img src="assets/overview.png" width="100%" alt="LAPA overview"></p>

1. **Practise** on training tasks and log, for every executed segment, the commanded subgoal *c*, the low-level planner's predicted terminal latent and the actual landing.
2. **Diagnose** each missed subgoal: a competence failure (*p* > *e*) means the low level could not reach it; a dynamics failure (*e* ≥ *p*) means its model was wrong.
3. **Adapt**: refit Φ if competence failures exceed ρ_H = 5 %, adapt the low-level model if dynamics failures exceed ρ_L = 50 %, then re-collect practice with the updated planner.

## Results

<a id="domains"></a>
<p align="center"><img src="assets/tasks.png" width="100%" alt="Domains"></p>

Success rate (%), mean over three seeds or released checkpoints. Offline: the hierarchy as trained offline; Φ, demo / Φ, agent: planning through Φ learned from 100k demonstrator transitions or from practice. <sup>†</sup>Held out until every setting was fixed.

| Hierarchy | Task set | Offline | Φ, demo | Φ, agent | LAPA, round 2 |
|---|---|:-:|:-:|:-:|:-:|
| HWM-style on LeWM | Push-T | 24.1 | 21.2 | 36.7 | **50.0** |
| HWM-style on LeWM | TwoRoom | 73.2 | 67.3 | 80.4 | **89.2** |
| HWM-style on LeWM | PointMaze<sup>†</sup> | 9.2 | 9.7 | 46.5 | **61.2** |
| H-JEPA, 2 levels | FourRoom, 2 rooms (120 steps) | 69.7 | 62.7 | 80.0 | **83.7** |
| H-JEPA, 2 levels | FourRoom, 3 rooms | 24.0 | 19.7 | 35.0 | **44.3** |
| HWM, 2 levels | FourRoom, 2 rooms (120 steps) | 57.7 | 49.3 | 70.3 | **77.0** |
| H-JEPA, 3 levels | FourRoom, 2 rooms (120 steps) | 51.3 | – | 74.0 | **92.7** |

The full table (17 combinations, with the low-level updates and the routed choice) is Table 2 of the paper; `paper_figures/make_tables.py` regenerates it from `paper_figures/data/`.

<p align="center"><img src="assets/routing.png" width="85%" alt="Attribution predicts when planning through Phi helps"></p>
<p align="center"><em>Attribution predicts when planning through Φ helps: the larger the share of competence failures, the larger the gain.</em></p>

## Repository layout

| Path | Contents |
|---|---|
| `lewm_family/` | HWM-style hierarchies on LeWM (Push-T, Cube, TwoRoom, Scene, PointMaze, LIBERO-Goal) |
| `released_models/` | Experiments on the released H-JEPA / HWM checkpoints (2 and 3 levels) |
| `analysis/` | Checks of the assumptions (App. C), attribution rules, drift, qualitative examples |
| `paper_figures/` | Statistics, tables and figures of the paper, with their input data (`data/`) |

### `lewm_family/`

All LeWM-family domains share `pusht/`; the environment variable `AIL_DOMAIN` selects the domain (`pusht` (default), `cube`, `tworoom`, `scene`, `pointmaze`, `libero`). Path constants are in `pusht/ail_common.py`.

- **Planner**: `hplan.py`, a two-level CEM with an optional Φ or κ. Evaluation and practice use `run_eval*.py` (`--split train` = practice).
- **Models**:
  - `hl_model.py` / `train_hl.py`: high level f_H.
  - `phi_model.py` / `train_phi.py`: landing model Φ.
  - `finetune_l1.py`: low-level adaptation.
  - `kappa_model.py` / `train_kappa.py`: miss-penalty baseline.
  - `train_hl_relabel.py`: relabelling baseline.
- **Attribution and routing**: `route.py` (p vs. e, ρ_H = 5 %, ρ_L = 50 %). `refit.py` / `refit_k.py` refit the models for one round of Alg. 1.
- **Rebuild (App. K)**: `plan_rebuild.py` writes the job graph; `train_phi.py --label model` fits Φ to the low level's predicted landings, `update_policies.py` runs the update policies under a fixed two-round budget, `analyze_rebuild.py` runs the paired statistics.
- **Experiment plans**: `plan_*.py` write job graphs, and `dag.py` runs them on the available GPUs.
- **Domain building**: `scene/` (Scene data and LeWM training), `maze/` (PointMaze data, rendering, BatchNorm recalibration), `libero/` (LIBERO-Goal conversion).
- **v2 additions** (top level of `lewm_family/`): `apply_v2_patch*.py`, `plan_v2_pm.py`, `idem_test.py`, `check_wm.py`, `unslim_pm.py`. These cover the Φ-verified goal hand-off, re-commanding landings and the pseudo-label ablation.

### `released_models/`

Both subfolders call the official H-JEPA code (commit `97054ec`, planners and evaluation configuration unchanged) and only add Φ, attribution and low-level adaptation.

- **Runner**: `ail_run_b.py` runs a batch of tasks; `--phi` / `--phi3` plans through Φ at level 2 / level 3. For every subgoal segment it logs the start, the subgoal, the low level's prediction and the landing.
- **Models**:
  - `phi_model.py` / `train_phi.py` (`--level 3` for the top interface of three-level models).
  - `route.py`.
  - `finetune_l1.py`.
  - `refit.py` (`--route3` = the recursive rule).
- **Plans**: `plan_c.py` / `plan_fam.py` (FourRoom, H-JEPA / HWM, 2 / 3 levels) and `plan_env.py` (Push-T, AntMaze, Cube). Jobs run with `dag2.py`.
- **Analysis**: `analyze_b.py`, `mech.py`, `fail_modes.py`, `strata.py`, `gap_ll.py`, `export_cells.py`.
- **Checkpoints**: the official checkpoints and data are on Hugging Face (`jepa-world-models/h-jepa`, seeds 42–44).

### `paper_figures/`

`stats.py` / `stats_released.py` run the paired permutation tests over tasks, the bootstrap CIs and the Holm correction. The `make_*.py` scripts generate the tables and figures from `data/*.json`.

<a id="setup"></a>
## Setup: paths

No script contains an absolute path. Every location comes from an environment variable:

| Variable | What it points to |
|---|---|
| `LAPA_ROOT` | Working tree of the LeWM-family experiments (`data/`, `runs/`, `logs/`, `external/`, `envs/`) |
| `LEWM_REPO` | LeWM checkout with its evaluation code and Push-T assets (default `$LAPA_ROOT/external/pusht_correct_table`) |
| `LEWM_PY` | Python interpreter of the LeWM environment (default `python`) |
| `LAPA_RELEASED_ROOT` | Working tree of the released-model experiments (`src/`, `tasks/`, `runs*/`, `home/` = `HJEPA_HOME`) |
| `HJEPA_OFFICIAL_ROOT` | Checkout of the official H-JEPA code (commit `97054ec`) |
| `LAPA_VIZ_ROOT` | Working tree for the qualitative figures (`inputs/`, `out/`, `models/`) |
| `MUJOCO_DIR` | MuJoCo 2.1 (default `~/.mujoco/mujoco210`) |
| `PY` | Interpreter used by the released-model `env.sh` files (default `python`) |

Python code falls back to the current directory when a variable is unset. Shell scripts stop with an error instead.

## Running an experiment

Each experiment is a job graph: a `plan_*.py` script writes it and `dag.py` (`dag2.py` for released models) runs it on the free GPUs. For example, the held-out PointMaze study of the LeWM family:

```bash
export LAPA_ROOT=/path/to/workdir LEWM_PY=/path/to/lewm/python
cd lewm_family/pusht
python plan_icml_newdom.py pointmaze > $LAPA_ROOT/logs/plan_pointmaze.json
python dag.py $LAPA_ROOT/logs/plan_pointmaze.json
```

The docstring of each `plan_*.py` describes its experiment.

## Not included

Model weights, datasets and raw evaluation logs are too large for this repository.

<a id="citation"></a>
## Citation

If you find this work useful, please cite our [paper](https://arxiv.org/abs/2612.04158):

```bibtex
@article{li2026lapa,
  title         = {Plan Where You Land: Closed-Loop Adaptation for Hierarchical World Models},
  author        = {Li, Jinhao and Zhang, Xinche and Xie, Shanghong and Wang, Annan and Ma, Zirong and Ma, Zhiyuan and Liu, Yixuan and Xia, Zhongye and Huo, Tianlin and Song, Sen and Han, Xueqiao},
  year          = {2026},
  eprint        = {2612.04158},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  journal       = {arXiv preprint arXiv:2612.04158}
}
```

## License

Apache License 2.0. See `LICENSE`.
