> **Status:** the example-episode figures are showcases: tasks on which LAPA succeeds and every other planner fails,
> chosen for contrast and clarity. Rules B1/B2 below do not select anything in the paper. A1/A2 (task overview) and B3
> (attribution examples) apply.

# Selection rules for the qualitative appendix figures (fixed before any per-task outcome was read)

Purpose: the task-overview figure and the example-episode figure must not be hand-picked. The rules below were written
before any per-task success flag or per-segment value of the runs used was opened. Every shown episode is a logged
evaluation episode of the paper's runs (server A runs), replayed exactly from its logged
executed actions; nothing is re-planned.

## Figure A: one task per domain
- A1. LeWM family (Push-T, Cube, TwoRoom, Scene, PointMaze): the first task (index 0) of evaluation seed 111 at the
  domain's longest goal offset (G = 150; TwoRoom G = 100), i.e. a task every method was evaluated on. Shown: the start
  and goal images the planner receives (archived dataset frames). If an archived frame cannot be read, it is re-rendered
  from the stored simulator state and checked against the archive.
- A2. Released H-JEPA / HWM checkpoints: the first task of each task distribution in Table 2 (FourRoom two-room and
  three-room, Push-T, AntMaze, Cube), from the task files the runs used.

## Figure B: example episodes and failed segments
- B1. PointMaze, G = 150, high-level seed 0. Tasks in the order (evaluation seed 111, 123, 222, 333, 444; then task
  index). Shown: the first task on which the offline HWM-style hierarchy (run tag nthier) fails and LAPA round 2
  (run tag ntours1) succeeds; both episodes.
- B2. Same order: the first task on which LAPA round 2 fails (shown with its own episode).
- B3. Failed segments by attribution class, offline hierarchy, high-level seed 0, G = 150, tasks in the order above,
  segments in temporal order. A segment is attributable as in the paper (fully executed, pursued a subgoal, miss
  m > tau = 75); class competence if p > e, dynamics otherwise.
  - Push-T (both classes occur): the first competence segment.
  - Cube (almost all failed segments are dynamics failures): the first dynamics segment.
- Latent commands have no decoder. PointMaze: shown at the agent position whose rendered frame has the nearest latent
  (dense grid of positions over the free space). Push-T / Cube: the offline training frame with the nearest latent.
  Captions state this.
- How common each shown pattern is: reported from the existing attribution numbers, not from the shown examples.

## Addendum (before the re-run's outcome was read)
- The selected Cube episode (server A, task 0 of seed 111, G = 150) cannot be replayed exactly on server C: from the first
  segment on, the replayed landing frames differ from the logged landing latents (squared latent distance 70-264),
  because server A ran Cube with its own OGBench/MuJoCo overlay and server C has MuJoCo 3.14. Control: a
  server C-logged Cube episode replays exactly on server C (landing latents within 1e-3). Push-T and PointMaze server A episodes
  replay exactly on server C (all steps, distances and success flags equal; latents within 1e-2).
- Therefore the Cube row uses a re-run of the same task on server C: same high-level model (md5 identical to server A's
  h0), same world model, same task sampling, seeding and planner settings; rule B3 is applied unchanged to that
  episode (first attributable dynamics segment). The caption says it is a re-run.
