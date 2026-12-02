#!/usr/bin/env python3
"""Minimal dependency-aware GPU job runner (stdlib only).

plan.json = {"jobs": [{"name", "cmd", "deps": [...], "gpu": true, "done": path|null, "prio": int, "env": {...}}],
             "gpus": [0, ..., 7], "per_gpu": 6, "cpu_slots": 8, "log_dir": "..."}
- A job whose `done` file already exists is skipped, so the runner is resumable.
- Ready jobs (all deps done) launch in priority order (lower first) on the least-loaded GPU.
- A failing job is retried once; after a second failure its dependents are marked blocked.
Progress: <log_dir>/state.json (rewritten every loop), events in <log_dir>/dag.log, one log per job.
Optional, for sharing GPUs with other runners:
- "max_gpu_procs": N  -> launch on a GPU only while it has fewer than N compute processes in total (all runners and
  users, from nvidia-smi; own launches of the last 2 minutes are counted even before they appear there).
- a file <log_dir>/per_gpu containing an integer overrides "per_gpu" while the runner is going.
- a file <log_dir>/gpus containing comma-separated GPU indices restricts new launches to those GPUs (re-read every
  loop; running jobs are not touched).
- On start, jobs whose command is still running (a "bash -c <cmd>" process, or the exec'd last command of <cmd>, left
  by an earlier runner) are adopted:
  they count as running and are judged by their done file when that process exits, so a restart never duplicates.
"""
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def gpu_procs():
    """Compute processes per GPU index (all users) from nvidia-smi, or None if the query fails."""
    try:
        q = lambda *a: subprocess.run(["nvidia-smi", *a, "--format=csv,noheader"], capture_output=True, text=True,
                                      timeout=60).stdout.strip().splitlines()
        uuid2i = {u.strip(): int(i) for i, u in (line.split(",") for line in q("--query-gpu=index,uuid"))}
        n = {i: 0 for i in uuid2i.values()}
        for line in q("--query-compute-apps=gpu_uuid"):
            if line.strip() in uuid2i:
                n[uuid2i[line.strip()]] += 1
        return n
    except Exception:
        return None


def find_orphans(cmds):
    """pid of every live process of a job: "bash -c <cmd>" with <cmd> in cmds, or the job's last command (after the final
    "&& ") when bash exec'd it directly (from /proc)."""
    tails = {c.rsplit("&& ", 1)[-1].strip(): n for c, n in cmds.items()}
    out = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            argv = open(f"/proc/{d}/cmdline", "rb").read().split(b"\0")
        except OSError:
            continue
        argv = [a.decode(errors="replace") for a in argv if a]
        if len(argv) >= 3 and argv[0].endswith("bash") and argv[1] == "-c" and argv[2] in cmds:
            out[cmds[argv[2]]] = int(d)
        elif " ".join(argv) in tails:          # bash exec'd the last command of "cd X && prog args" itself
            out[tails[" ".join(argv)]] = int(d)
    return out


def alive(pid):
    try:
        st = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[0]
        return st != "Z"
    except OSError:
        return False


def main() -> None:
    plan = json.load(open(sys.argv[1]))
    log_dir = plan["log_dir"]
    os.makedirs(log_dir, exist_ok=True)
    jobs = {j["name"]: j for j in plan["jobs"]}
    if len(jobs) != len(plan["jobs"]):
        raise SystemExit("duplicate job names")
    for j in plan["jobs"]:
        for d in j.get("deps", []):
            if d not in jobs:
                raise SystemExit(f"{j['name']}: unknown dependency {d}")
    index = {j["name"]: i for i, j in enumerate(plan["jobs"])}
    order = sorted(jobs, key=lambda n: (jobs[n].get("prio", 100), index[n]))
    state = {n: "pending" for n in jobs}
    tries = {n: 0 for n in jobs}
    running = {}
    gpu_load = {g: 0 for g in plan["gpus"]}
    cpu_running = 0
    ev = open(os.path.join(log_dir, "dag.log"), "a")

    def event(msg: str) -> None:
        ev.write(f"{now()} {msg}\n")
        ev.flush()

    for n in order:
        d = jobs[n].get("done")
        if d and os.path.exists(d):
            state[n] = "done"
    event(f"start: {len(jobs)} jobs, {sum(s == 'done' for s in state.values())} already done")
    adopted = {}
    for n, pid in find_orphans({jobs[n]["cmd"]: n for n in order if state[n] == "pending"}).items():
        adopted[n] = pid
        state[n] = "running"
        event(f"adopt {n} pid={pid}")
    counts = {}
    while True:
        for n, pid in list(adopted.items()):
            if alive(pid):
                continue
            del adopted[n]
            d = jobs[n].get("done")
            if d and os.path.exists(d):
                state[n] = "done"
                event(f"done {n} (adopted)")
            else:
                tries[n] += 1
                state[n] = "pending"
                event(f"FAIL (retry) {n} (adopted, no done file)")
        for n, (p, g, t0) in list(running.items()):
            rc = p.poll()
            if rc is None:
                continue
            del running[n]
            if g is None:
                cpu_running -= 1
            else:
                gpu_load[g] -= 1
            d = jobs[n].get("done")
            if rc == 0 and (not d or os.path.exists(d)):
                state[n] = "done"
                event(f"done {n} {time.time() - t0:.0f}s")
            else:
                tries[n] += 1
                state[n] = "pending" if tries[n] < 2 else "failed"
                event(f"{'FAIL (retry)' if tries[n] < 2 else 'FAILED'} {n} rc={rc}")
        changed = True
        while changed:
            changed = False
            for n in order:
                if state[n] == "pending" and any(state[d] in ("failed", "blocked") for d in jobs[n].get("deps", [])):
                    state[n] = "blocked"
                    changed = True
                    event(f"blocked {n}")
        per_gpu = plan["per_gpu"]
        try:
            per_gpu = int(open(os.path.join(log_dir, "per_gpu")).read().strip())
        except (OSError, ValueError):
            pass
        allowed = set(gpu_load)
        try:
            allowed &= {int(x) for x in open(os.path.join(log_dir, "gpus")).read().replace(",", " ").split()}
        except (OSError, ValueError):
            pass
        procs = gpu_procs() if plan.get("max_gpu_procs") else None
        recent = {g: 0 for g in gpu_load}
        for p_, g_, t_ in running.values():
            if g_ is not None and time.time() - t_ < 120:
                recent[g_] += 1
        for n in order:
            if state[n] != "pending" or any(state[d] != "done" for d in jobs[n].get("deps", [])):
                continue
            j = jobs[n]
            env = dict(os.environ)
            env.update(j.get("env", {}))
            if j.get("gpu", True):
                if procs is not None:
                    total = {k: procs.get(k, 0) + recent[k] for k in gpu_load}
                    ok = [k for k in gpu_load if k in allowed and gpu_load[k] < per_gpu and total[k] < plan["max_gpu_procs"]]
                    if not ok:
                        continue
                    g = min(ok, key=lambda k: (total[k], gpu_load[k]))
                    recent[g] += 1
                else:
                    if not allowed:
                        continue
                    g = min(allowed, key=lambda k: gpu_load[k])
                    if gpu_load[g] >= per_gpu:
                        continue
                env["CUDA_VISIBLE_DEVICES"] = str(g)
                gpu_load[g] += 1
            else:
                if cpu_running >= plan.get("cpu_slots", 8):
                    continue
                g = None
                cpu_running += 1
            lf = open(os.path.join(log_dir, n + ".log"), "a")
            p = subprocess.Popen(["bash", "-c", j["cmd"]], stdout=lf, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, env=env, cwd=j.get("cwd"))
            running[n] = (p, g, time.time())
            state[n] = "running"
            event(f"launch {n} gpu={g}")
        counts = {}
        for s in state.values():
            counts[s] = counts.get(s, 0) + 1
        with open(os.path.join(log_dir, "state.json"), "w") as f:
            json.dump({"time": now(), "counts": counts, "gpu_load": gpu_load, "running": sorted(running),
                       "failed_or_blocked": [n for n in order if state[n] in ("failed", "blocked")]}, f, indent=1)
        if not running and not adopted and not any(s == "pending" for s in state.values()):
            break
        time.sleep(10)
    event(f"finished: {counts}")


if __name__ == "__main__":
    main()
