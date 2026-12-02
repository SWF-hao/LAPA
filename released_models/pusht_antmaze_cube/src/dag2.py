#!/usr/bin/env python3
"""Dependency-aware GPU job runner (stdlib only), version 2: hot plan reload, restart without losing running jobs.

plan.json = {"jobs": [{"name", "cmd", "deps": [...], "gpu": true, "done": path|null, "prio": number}],
             "gpus": [0, ...], "per_gpu": 1, "cpu_slots": 8, "log_dir": "...", "min_free_mb": 15500}
- A job whose `done` file exists is skipped; ready jobs launch in priority order (lower first, then plan order).
- Jobs run in their own session (setsid): killing the runner (or its tmux) leaves them running, and the next runner
  adopts them: a live "bash -c <cmd>" process, or the exec'd last command of <cmd> (matched without its interpreter
  path), counts as running on the GPU of its CUDA_VISIBLE_DEVICES and is judged by its done file when it exits.
- The plan file is re-read when it changes: new jobs are added, pending jobs take the new definition and priority,
  jobs that left the plan and have not started are dropped, failed jobs whose command changed are retried.
- "min_free_mb": a GPU job launches only on a GPU with at least that much free memory (other users share the GPUs).
- A failing job is retried twice (after 2 minutes); after the third failure its dependents are blocked.
- Files in <log_dir>: `gpus` (comma-separated indices: restricts new launches), `per_gpu` (integer override, or
  per-GPU caps "g:c g:c ..." for the listed GPUs, others keep the plan's per_gpu),
  state.json (rewritten every loop), dag.log (events), one log per job.
Usage: dag2.py plan.json [--dry]   (--dry: print adoptions and what would launch now, start nothing)
"""
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def gpu_free_mb():
    """Free memory (MiB) per GPU index from nvidia-smi, or None if the query fails."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=60).stdout.strip().splitlines()
        return {int(i): int(m) for i, m in (line.split(",") for line in out)}
    except Exception:
        return None


def find_orphans(cmds):
    """{job: pid} of live job processes: "bash -c <cmd>", or the last command of <cmd> (after the final "&& ") when bash
    exec'd it directly; the interpreter (first word) is not compared, as the plan may name it by a variable."""
    tails, tails_np = {}, {}
    for c, n in cmds.items():
        t = c.rsplit("&& ", 1)[-1].strip()
        tails[t] = n
        if " " in t:
            tails_np[t.split(" ", 1)[1].strip()] = n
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
        elif " ".join(argv) in tails:
            out.setdefault(tails[" ".join(argv)], int(d))
        elif len(argv) > 1 and " ".join(argv[1:]) in tails_np:
            out.setdefault(tails_np[" ".join(argv[1:])], int(d))
    return out


def proc_gpu(pid):
    try:
        for kv in open(f"/proc/{pid}/environ", "rb").read().split(b"\0"):
            if kv.startswith(b"CUDA_VISIBLE_DEVICES="):
                return int(kv.split(b"=", 1)[1].decode().split(",")[0])
    except (OSError, ValueError):
        pass
    return None


def alive(pid):
    try:
        st = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[0]
        return st != "Z"
    except OSError:
        return False


def load_plan(path):
    plan = json.load(open(path))
    names = [j["name"] for j in plan["jobs"]]
    if len(set(names)) != len(names):
        raise ValueError("duplicate job names")
    known = set(names)
    for j in plan["jobs"]:
        for d in j.get("deps", []):
            if d not in known:
                raise ValueError(f"{j['name']}: unknown dependency {d}")
    return plan


def main() -> None:
    path = sys.argv[1]
    dry = "--dry" in sys.argv[2:]
    plan = load_plan(path)
    mtime = os.path.getmtime(path)
    log_dir = plan["log_dir"]
    os.makedirs(log_dir, exist_ok=True)
    jobs = {j["name"]: j for j in plan["jobs"]}
    index = {j["name"]: i for i, j in enumerate(plan["jobs"])}
    order = sorted(jobs, key=lambda n: (jobs[n].get("prio", 100), index[n]))
    state = {n: "pending" for n in jobs}
    tries = {n: 0 for n in jobs}
    not_before = {}
    running = {}
    gpu_load = {g: 0 for g in plan["gpus"]}
    cpu_running = 0
    ev = sys.stdout if dry else open(os.path.join(log_dir, "dag.log"), "a")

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
        g = proc_gpu(pid) if jobs[n].get("gpu", True) else None
        if g not in gpu_load:
            g = None
        adopted[n] = (pid, g)
        state[n] = "running"
        if g is not None:
            gpu_load[g] += 1
        event(f"adopt {n} pid={pid} gpu={g}")
    counts = {}
    while True:
        # ---- plan reload
        try:
            mt = os.path.getmtime(path)
        except OSError:
            mt = mtime
        if mt != mtime:
            mtime = mt
            try:
                new = load_plan(path)
                added = changed_n = dropped = 0
                names = set()
                for i, j in enumerate(new["jobs"]):
                    n = j["name"]
                    names.add(n)
                    index[n] = i
                    if n not in jobs:
                        jobs[n], tries[n] = j, 0
                        d = j.get("done")
                        state[n] = "done" if d and os.path.exists(d) else "pending"
                        added += 1
                    elif state[n] in ("running", "done"):
                        jobs[n]["prio"] = j.get("prio", 100)
                    else:
                        if j["cmd"] != jobs[n]["cmd"]:
                            changed_n += 1
                            tries[n] = 0
                            if state[n] == "failed":
                                state[n] = "pending"
                        jobs[n] = j
                        if state[n] in ("dropped", "blocked"):
                            state[n] = "pending"
                        d = j.get("done")
                        if state[n] == "pending" and d and os.path.exists(d):
                            state[n] = "done"     # produced outside the runner
                for n in jobs:
                    if n not in names:
                        index[n] = 10 ** 9
                        if state[n] in ("pending", "blocked"):
                            state[n] = "dropped"
                            dropped += 1
                for g in new["gpus"]:
                    gpu_load.setdefault(g, 0)
                plan = new
                order = sorted(jobs, key=lambda n: (jobs[n].get("prio", 100), index[n]))
                event(f"reload: {added} new, {changed_n} changed, {dropped} dropped, {len(jobs)} jobs")
            except Exception as e:  # keep the current plan
                event(f"reload failed: {e!r}")
        # ---- finished jobs
        for n, (pid, g) in list(adopted.items()):
            if alive(pid):
                continue
            del adopted[n]
            if g is not None:
                gpu_load[g] -= 1
            d = jobs[n].get("done")
            if d and os.path.exists(d):
                state[n] = "done"
                event(f"done {n} (adopted)")
            else:
                tries[n] += 1
                state[n] = "pending" if tries[n] < 3 else "failed"
                not_before[n] = time.time() + 120
                event(f"{'FAIL (retry)' if tries[n] < 3 else 'FAILED'} {n} (adopted, no done file)")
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
                state[n] = "pending" if tries[n] < 3 else "failed"
                not_before[n] = time.time() + 120
                event(f"{'FAIL (retry)' if tries[n] < 3 else 'FAILED'} {n} rc={rc}")
        changed = True
        while changed:
            changed = False
            for n in order:
                if state[n] == "pending" and any(state[d] in ("failed", "blocked", "dropped")
                                                 for d in jobs[n].get("deps", [])):
                    state[n] = "blocked"
                    changed = True
                    event(f"blocked {n}")
        # ---- launches
        per_gpu = plan.get("per_gpu", 1)
        cap = {}
        try:
            txt = open(os.path.join(log_dir, "per_gpu")).read().strip()
            if ":" in txt:
                cap = {int(a): int(b) for a, b in (t.split(":") for t in txt.replace(",", " ").split())}
            else:
                per_gpu = int(txt)
        except (OSError, ValueError):
            pass
        allowed = set(gpu_load)
        try:
            allowed &= {int(x) for x in open(os.path.join(log_dir, "gpus")).read().replace(",", " ").split()}
        except (OSError, ValueError):
            pass
        free = None
        launched = set()
        for n in order:
            if state[n] != "pending" or any(state[d] != "done" for d in jobs[n].get("deps", [])):
                continue
            if time.time() < not_before.get(n, 0):
                continue
            j = jobs[n]
            env = dict(os.environ)
            env.update(j.get("env", {}))
            if j.get("gpu", True):
                ok = [k for k in allowed if gpu_load[k] < cap.get(k, per_gpu) and k not in launched]
                if not ok:
                    continue
                need = j.get("mem_mb", plan.get("min_free_mb", 0))
                if need:
                    if free is None:
                        free = gpu_free_mb() or {}
                    ok = [k for k in ok if free.get(k, 0) >= need]
                    if not ok:
                        continue
                g = min(ok, key=lambda k: (gpu_load[k], -free.get(k, 0) if free else 0, k))
                env["CUDA_VISIBLE_DEVICES"] = str(g)
                launched.add(g)          # one launch per GPU and loop: the free-memory reading is then stale
            else:
                if cpu_running >= plan.get("cpu_slots", 8):
                    continue
                g = None
            if dry:
                event(f"would launch {n} gpu={g} prio={j.get('prio')}")
                continue
            if g is None:
                cpu_running += 1
            else:
                gpu_load[g] += 1
            lf = open(os.path.join(log_dir, n.replace("/", "_") + ".log"), "a")
            p = subprocess.Popen(["bash", "-c", j["cmd"]], stdout=lf, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, env=env, cwd=j.get("cwd"), start_new_session=True)
            running[n] = (p, g, time.time())
            state[n] = "running"
            event(f"launch {n} gpu={g}")
        counts = {}
        for s in state.values():
            counts[s] = counts.get(s, 0) + 1
        if dry:
            event(f"dry run: {counts} gpu_load={gpu_load} adopted={sorted(adopted)}")
            return
        with open(os.path.join(log_dir, "state.json.tmp"), "w") as f:
            json.dump({"time": now(), "counts": counts, "gpu_load": gpu_load, "running": sorted(running),
                       "adopted": sorted(adopted),
                       "failed_or_blocked": [n for n in order if state[n] in ("failed", "blocked")]}, f, indent=1)
        os.replace(os.path.join(log_dir, "state.json.tmp"), os.path.join(log_dir, "state.json"))
        if not running and not adopted and not any(s == "pending" for s in state.values()):
            if not os.path.exists(os.path.join(log_dir, "keep")):
                break
        time.sleep(10)
    event(f"finished: {counts}")


if __name__ == "__main__":
    main()
