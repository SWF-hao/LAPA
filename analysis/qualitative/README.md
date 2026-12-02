# Qualitative examples

Scripts (`src/`) and slim inputs (`data/`) of the qualitative figures. The figures are visualisations only: no table or number of the paper comes from them. `SELECTION_RULES.md` states how the examples were chosen.

- `extract_episodes.py`: extract logged episodes (records, segment latents, executed plans).
- `replay_pm.py`, `replay_pm2.py`, `replay_seg.py`: replay logged episodes and render the landings.
- `rerun_cube_task0.py`, `rerun_show.py`: re-runs of held-out tasks for the figures.
- `prep_*.py`: write the figure inputs in `data/`; the figures are drawn by `paper_figures/make_fig_*.py`.
