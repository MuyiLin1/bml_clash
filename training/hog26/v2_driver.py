"""The v2 driver: runs the whole plan as a queue of tasks, by itself, within the share of the machine it is given.

usage: bash ctl.sh start          (starts this in tmux session "v2"; see ctl.sh for pause/resume/share/stop)
       python v2_driver.py --dry  (prints the task list as it stands and what could start now; starts nothing)

How it works:
  - plan() lists every task: its command, what it needs first, and whether it uses the GPU or only CPUs.
    Later stages appear once the decision before them is written (runs/v2/decisions.json).
  - Every 20 s it starts whatever is ready and fits: GPU jobs up to the "slots" the share and the speed test
    allow, one CPU-heavy job (scoring) on the cores left over, and quick jobs (decisions) at once.
  - A task is done when its command exits 0 (runs/v2/done/<task>). A training chunk that was paused exits 3
    and simply starts again later from its checkpoint. A task that fails 3 times is marked failed
    (runs/v2/failed/<task>) and everything that needs it waits; the report lists it.
  - All our processes run at low priority (nice 10) and only on the share's cores, so others' jobs come first.
  - Each task's exit code goes to a file, so if this driver dies its jobs carry on, and a new driver picks
    them up instead of starting them twice.
"""
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

from v2_config import (MAX_BIG_JOBS, gpu_need)
from v2_config import (CHAMPION_CAP, CHUNK, CONTINUED_FROM_V2, CORES_PER_RUN, DONE_DIR, EVAL_DIR, GPU_MB,
                       LADDER, LANE1, LOOKAHEAD_GRID, MAX_GPU_JOBS, MIN_FREE_RAM_GB, NICE_LOW, PLAN,
                       PLATEAU_CHUNKS, PLATEAU_GAIN, QUICK, RUN_DIR, SEEDS_2D, SIZE_ORDER, STAGE_2A_STEPS,
                       STAGE_2B_STEPS, STAGE_2C_STEPS, TOTAL_CORES, V2_TAGS, V2, V2_RUN_DIR, V3_STEPS,
                       mlabel, parse_run, run_dir, run_name)
from common import RUNS

HERE = Path(__file__).resolve().parent
PY = str(HERE / ".venv" / "bin" / "python")
LOGS, EXITS, FAILED = V2 / "logs", V2 / "exit", V2 / "failed"
PAUSED, STOP, SHARE, STATE = V2 / "PAUSED", V2 / "STOP", V2 / "share", V2 / "state.json"
PRIORITY = V2 / "priority"       # "low" (nice NICE_LOW) or "normal" (nice 0): `bash ctl.sh priority low`
INTERRUPTED, MAX_TRIES, TICK = 3, 5, 20
BASELINES = {"base_pro_hog": RUNS / "clone_1000", "base_hog_v1": RUNS / "hog_v1",
             "base_kl_med": RUNS / "field_kl_med", "base_kl_loose": RUNS / "field_kl_loose",
             "base_kl_tight": RUNS / "field_kl_tight", "base_field_clone": RUNS / "field" / "clone"}


class Task:
    def __init__(self, name, cmd, kind, deps=(), size="XS", rank=(0,), exclusive=False, run=None):
        self.name, self.cmd, self.kind, self.deps = name, cmd, kind, list(deps)
        self.size, self.rank, self.exclusive, self.run = size, rank, exclusive, run
        # GPU memory budget; a training chunk's grows with its batch. "big": an S/M/L training chunk.
        self.gpu_mb = gpu_need(size, parse_run(run)[1]) if run else GPU_MB[size]
        self.big = bool(run) and size != "XS"


def done(name):
    return (DONE_DIR / name).exists()


def failed(name):
    return (FAILED / name).exists()


def load(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def field_score(label):
    path = EVAL_DIR / f"{label}.json"
    return json.loads(path.read_text())["field_score"] if path.is_file() else None


# ----------------------------------------------------------------------------------------------- the plan
def plan():
    tasks = []

    def add(*args, **kwargs):
        tasks.append(Task(*args, **kwargs))

    def chunks(run, start, end, deps, stage):
        """Train run from start to end in CHUNK steps, scoring the bot after each chunk."""
        size = parse_run(run)[0]
        outside = PLAN == "v3" and run in CONTINUED_FROM_V2      # its start was trained by v2, not here
        for m in range(start + CHUNK, end + 1, CHUNK):
            tag = f"{run}@{mlabel(m)}"
            first = m - CHUNK == start
            prev = [] if m - CHUNK <= 0 or (outside and first) else [f"train:{run}@{mlabel(m - CHUNK)}"]
            add(f"train:{tag}", [PY, "-u", "v2_selfplay.py", run, str(m)], "gpu", deps + prev, size,
                (stage, m), run=run)
            add(f"eval:{tag}", [PY, "-u", "v2_eval.py", str(run_dir(run) / "at" / mlabel(m)),
                                tag, "--procs", "{procs}"], "cpu", [f"train:{tag}"] + (["ruler"] if PLAN == "v2" else []), rank=(stage, m))

    if PLAN == "v3":
        plan_v3(add, chunks)
        tasks.sort(key=lambda t: t.rank)
        return tasks

    # Step 1: speed test, ruler, pro targets, bigger starting bots, scores of the bots we already have.
    add("speedtest", [PY, "-u", "v2_speedtest.py", "{slots}"], "gpu", rank=(1, 0), exclusive=True)
    add("ruler", [PY, "-u", "v2_ruler.py"], "gpu", rank=(1, 1))
    add("pro_rates", [PY, "-u", "v2_pro_rates.py", "{procs}"], "cpu", rank=(1, 0))
    for i, size in enumerate(s for s in LADDER if s != "XS"):
        for which in ("pro", "field"):
            add(f"clone:{size}:{which}", [PY, "-u", "v2_clone.py", size, which], "gpu", size=size, rank=(1, 2 + i))
    for label, bot in BASELINES.items():
        add(f"eval:{label}", [PY, "-u", "v2_eval.py", str(bot), label, "--procs", "{procs}"], "cpu", ["ruler"],
            rank=(1, 1))
    add("lookahead:hog_v1", [PY, "-u", "v2_lookahead.py", str(RUNS / "hog_v1"), "hog_v1", "--procs", "{procs}"],
        "cpu", ["ruler"], rank=(9, 0))

    # Step 2a: the size ladder.
    for size in LADDER:
        clones = [] if size == "XS" else [f"clone:{size}:pro", f"clone:{size}:field"]
        chunks(run_name(size), 0, STAGE_2A_STEPS, clones, 2)
    m2a = mlabel(STAGE_2A_STEPS)
    add("decide:2a", [PY, "-u", "v2_decide.py", "2a"], "light",
        [f"eval:{run_name(s)}@{m2a}" for s in LADDER], rank=(2, 0))
    decisions = load(V2 / "decisions.json")

    # Step 2b: each variation on its own, at the chosen size.
    if "size" in decisions and done("decide:2a"):
        size = decisions["size"]
        for tag in V2_TAGS:
            chunks(run_name(size, [tag]), 0, STAGE_2B_STEPS, ["decide:2a"], 3)
        m2b = mlabel(STAGE_2B_STEPS)
        add("decide:2b", [PY, "-u", "v2_decide.py", "2b"], "light",
            [f"eval:{run_name(size, [t])}@{m2b}" for t in V2_TAGS] + [f"eval:{run_name(size)}@{m2b}"],
            rank=(3, 0))

    # Step 2c: combinations (and the base run carried on), to 40M.
    if "combos" in decisions and done("decide:2b"):
        size = decisions["size"]
        runs = [run_name(size)] + [run_name(size, combo) for combo in decisions["combos"]]
        chunks(run_name(size), STAGE_2B_STEPS, STAGE_2C_STEPS, ["decide:2b"], 4)
        for run in runs[1:]:
            start = STAGE_2B_STEPS if len(parse_run(run)[1]) == 1 else 0   # a single variation carries on
            chunks(run, start, STAGE_2C_STEPS, ["decide:2b"], 4)
        m2c = mlabel(STAGE_2C_STEPS)
        add("decide:2c", [PY, "-u", "v2_decide.py", "2c"], "light", [f"eval:{r}@{m2c}" for r in runs],
            rank=(4, 0))

    # Step 2d: extra random starts of the best recipe, and the champion run until it stops improving.
    # Step 3 on the best bot so far: lookahead.
    if "best" in decisions and done("decide:2c"):
        best = decisions["best"]
        size, tags, _seed = parse_run(best)
        add(f"lookahead:{best}", [PY, "-u", "v2_lookahead.py", str(RUN_DIR / best / "at" / mlabel(STAGE_2C_STEPS)),
                                  best, "--procs", "{procs}"], "cpu", ["decide:2c"], rank=(9, 1))
        for seed in SEEDS_2D:
            chunks(run_name(size, tags, seed), 0, STAGE_2C_STEPS, ["decide:2c"], 5)
        m, history = STAGE_2C_STEPS, []
        while m < CHAMPION_CAP:
            score = field_score(f"{best}@{mlabel(m)}")
            if score is None and m > STAGE_2C_STEPS:
                break                                    # wait for this chunk's score before planning the next
            history.append(score)
            if len(history) > PLATEAU_CHUNKS and \
                    max(history[-PLATEAU_CHUNKS:]) < max(history[:-PLATEAU_CHUNKS]) + PLATEAU_GAIN:
                break                                    # plateau: the champion is finished
            chunks(best, m, m + CHUNK, ["decide:2c"], 6)
            m += CHUNK
    tasks.sort(key=lambda t: t.rank)
    return tasks


def plan_v3(add, chunks):
    """v3: lane 1 = bigger networks with the batch fix; lane 2 = the batch idea pushed further on XS, then
    combinations; lane 3 = lookahead settings. Then the champion: best size + best recipe, 3 seeds, the first
    carried on until it stops improving, and scored with the best lookahead."""
    steps = V3_STEPS
    m40 = mlabel(steps)
    # Freeze finished bots (read-only copies, usable as "past" opponents).
    for size in ("XS", "S", "M"):
        add(f"freeze:{size}", [PY, "-u", "v3_freeze.py", size], "gpu", size="XS", rank=(1, 0))

    # Lane 1 (GPU): S and M with the batch fix (M also with calmer updates); v2's plain S carried on to 40M.
    for run in LANE1:
        chunks(run, 0, steps, [], 2)
    if not QUICK:
        chunks("S-base-s0", 20_000_000, 40_000_000, [], 2)
    for run, size in zip(LANE1, ("S", "M")):
        add(f"freeze:{size}:{run}", [PY, "-u", "v3_freeze.py", size], "gpu", [f"train:{run}@{m40}"], "XS",
            rank=(2, steps + 1))

    # Lane 2 (XS, several at once): bigger batches, calmer updates, frozen opponents.
    lane2 = ["XS-batch8k-s0", "XS-batch16k-s0", "XS-batch+lr-s0", "XS-batch+past-s0"]
    for run in lane2:
        chunks(run, 0, steps, ["freeze:XS"] if "past" in run else [], 2)
    add("decide:3a", [PY, "-u", "v2_decide.py", "3a"], "light", [f"eval:{r}@{m40}" for r in lane2], rank=(3, 0))
    decisions = load(V2 / "decisions.json")
    if "combos3" in decisions and done("decide:3a"):
        combos = [run_name("XS", c) for c in decisions["combos3"]]
        for run in combos:
            chunks(run, 0, steps, ["decide:3a"], 3)
        add("decide:3b", [PY, "-u", "v2_decide.py", "3b"], "light", [f"eval:{r}@{m40}" for r in combos],
            rank=(3, 1))

    # Lane 3 (CPU): lookahead settings, on v2's best bot.
    best_v2 = V2_RUN_DIR / "XS-batch-s2" / "at" / "040M"
    labels = []
    for horizon, top_k, rollouts in LOOKAHEAD_GRID:
        label = f"XS-batch-s2_h{horizon}k{top_k}r{rollouts}"
        labels.append(f"lookahead:{label}")
        add(labels[-1], [PY, "-u", "v2_lookahead.py", str(best_v2), label, "--procs", "{procs}",
                         "--horizon", str(horizon), "--top-k", str(top_k), "--rollouts", str(rollouts)],
            "cpu", rank=(9, 0))
    add("decide:look", [PY, "-u", "v2_decide.py", "look"], "light", labels, rank=(9, 1))

    # Champion: best size and recipe (needs lanes 1 and 2), 3 seeds to 40M, then seed 0 until it stops improving.
    lane1_evals = [f"eval:{r}@{m40}" for r in LANE1] + ([] if QUICK else [f"eval:S-base-s0@{m40}"])
    add("decide:3c", [PY, "-u", "v2_decide.py", "3c"], "light", ["decide:3b"] + lane1_evals, rank=(4, 0))
    if "champion" in decisions and done("decide:3c"):
        best = decisions["champion"]
        size, tags, _ = parse_run(best)
        frozen = [f"freeze:{size}:{r}" for r in LANE1 if parse_run(r)[0] == size] if "past" in tags else []
        for seed in (0, 1, 2):
            chunks(run_name(size, tags, seed), 0, steps, ["decide:3c"] + frozen, 5)
        if "lookahead" in decisions and done("decide:look"):
            horizon, top_k, rollouts = decisions["lookahead"]
            add(f"lookahead:{best}", [PY, "-u", "v2_lookahead.py", str(run_dir(best) / "at" / m40), best,
                                      "--procs", "{procs}", "--horizon", str(horizon), "--top-k", str(top_k),
                                      "--rollouts", str(rollouts)],
                "cpu", [f"train:{best}@{m40}"], rank=(9, 2))
        m, history = steps, []
        while m < CHAMPION_CAP:
            score = field_score(f"{best}@{mlabel(m)}")
            if score is None:
                break                                    # wait for this chunk's score before planning the next
            history.append(score)
            if len(history) > PLATEAU_CHUNKS and \
                    max(history[-PLATEAU_CHUNKS:]) < max(history[:-PLATEAU_CHUNKS]) + PLATEAU_GAIN:
                break                                    # plateau: the champion is finished
            chunks(best, m, m + CHUNK, ["decide:3c"], 6)
            m += CHUNK


# ----------------------------------------------------------------------------------------------- the machine
def read_nice():
    """v2 always ran low (nice 10). v3 runs at normal priority unless `bash ctl.sh priority low`."""
    if PLAN == "v2":
        return 10
    try:
        return NICE_LOW if PRIORITY.read_text().strip() == "low" else 0
    except OSError:
        return 0


def renice(pgid, value):
    """Lower a running job's priority (raising it again needs root, so only new jobs get "normal" back)."""
    for proc in Path("/proc").iterdir():
        if proc.name.isdigit():
            try:
                if os.getpgid(int(proc.name)) == pgid and os.getpriority(os.PRIO_PROCESS, int(proc.name)) < value:
                    os.setpriority(os.PRIO_PROCESS, int(proc.name), value)
            except (OSError, ProcessLookupError):
                continue


def read_share():
    try:
        return max(10, min(100, int(SHARE.read_text().strip())))
    except (OSError, ValueError):
        return 100


def free_ram_gb():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1e6
    return 0.0


def gpu_total_mb():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return int(out.split()[0]) if out.strip() else 0


def gpu_used_by_others_mb(ours):
    """GPU memory held by processes that are not ours (other people's jobs)."""
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    used = 0
    for line in out.strip().splitlines():
        pid, mb = (int(x) for x in line.split(","))
        if pid not in ours:
            used += mb
    return used


def group_pids(pgids):
    """Every process in the given process groups."""
    pids = set()
    for proc in Path("/proc").iterdir():
        if proc.name.isdigit():
            try:
                if os.getpgid(int(proc.name)) in pgids:
                    pids.add(int(proc.name))
            except (OSError, ProcessLookupError):
                continue
    return pids


def group_tids(pgid):
    """Every thread of every process in a process group (for pinning to cores)."""
    tids = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            if os.getpgid(int(proc.name)) == pgid:
                tids += [int(t.name) for t in (proc / "task").iterdir()]
        except (OSError, ProcessLookupError):
            continue
    return tids


def pin(pgid, cores):
    for tid in group_tids(pgid):
        try:
            os.sched_setaffinity(tid, cores)
        except OSError:
            pass


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def signal_group(pgid, sig):
    try:
        os.killpg(pgid, sig)
    except OSError:
        pass


# ----------------------------------------------------------------------------------------------- the loop
class Driver:
    def __init__(self):
        for folder in (DONE_DIR, LOGS, EXITS, FAILED, RUN_DIR, EVAL_DIR):
            folder.mkdir(parents=True, exist_ok=True)
        self.running = {}        # name -> {"pid", "task", "frozen", "asked_stop", "popen"}
        self.tries = {}
        self.cores = None
        self.nice = None
        old = load(STATE).get("jobs", {})
        sizes = {t.name: (t.gpu_mb, t.big) for t in plan()}
        for name, job in old.items():           # jobs a previous driver left running: watch, do not restart
            if job["kind"] == "gpu" and name in sizes:
                job["gpu_mb"], job["big"] = sizes[name]
            if alive(job["pid"]):
                self.running[name] = {"pid": job["pid"], "task": None, "frozen": job.get("frozen", False),
                                      "asked_stop": False, "popen": None, "kind": job["kind"], "run": job.get("run"),
                                      "gpu_mb": job.get("gpu_mb", 0), "big": job.get("big", False)}
                print(f"adopted {name} (pid {job['pid']}) from the previous driver", flush=True)

    def slots(self, share_cores):
        speed = load(V2 / "speed.json")
        # Before the speed test: one GPU job at a time. If it failed for good: 2, a safe middle. v3: no test.
        if PLAN == "v3":
            cap = MAX_GPU_JOBS
        else:
            cap = speed.get("max_at_once", 1) if done("speedtest") else 2 if failed("speedtest") else 1
        return max(0, min(MAX_GPU_JOBS, cap, share_cores // CORES_PER_RUN)), \
            max(1, min(MAX_GPU_JOBS, share_cores // CORES_PER_RUN))

    def launch(self, task, cores, procs, slots_untested):
        cmd = [part.replace("{procs}", str(procs)).replace("{slots}", str(slots_untested)) for part in task.cmd]
        if task.run and task.name.startswith("train:"):
            (RUN_DIR / task.run / "control").unlink(missing_ok=True)   # a stale "q" would stop it at once
        exit_file = EXITS / task.name
        exit_file.unlink(missing_ok=True)
        log = open(LOGS / f"{task.name}.log", "a")
        log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {shlex.join(cmd)}\n")
        log.flush()

        nice = read_nice()

        def setup():
            os.setpgrp()
            os.nice(nice)
            os.sched_setaffinity(0, cores)

        popen = subprocess.Popen(["bash", "-c", f"{shlex.join(cmd)}; echo $? > {shlex.quote(str(exit_file))}"],
                                 cwd=HERE, stdout=log, stderr=subprocess.STDOUT, preexec_fn=setup)
        self.running[task.name] = {"pid": popen.pid, "task": task, "frozen": False, "asked_stop": False,
                                   "popen": popen, "kind": task.kind, "run": task.run,
                                   "gpu_mb": task.gpu_mb if task.kind == "gpu" else 0, "big": task.big}
        print(f"{time.strftime('%H:%M:%S')} start {task.name} (procs {procs})", flush=True)

    def reap(self):
        finished = False
        for name, job in list(self.running.items()):
            if job["popen"] is not None:
                if job["popen"].poll() is None:
                    continue
            elif alive(job["pid"]):
                continue
            del self.running[name]
            finished = True
            try:
                code = int((EXITS / name).read_text().strip())
            except (OSError, ValueError):
                code = None
            if code == 0:
                (DONE_DIR / name).touch()
                print(f"{time.strftime('%H:%M:%S')} done  {name}", flush=True)
            elif code == INTERRUPTED or job["asked_stop"]:
                print(f"{time.strftime('%H:%M:%S')} stopped {name}; it will carry on later", flush=True)
            else:
                self.tries[name] = self.tries.get(name, 0) + 1
                print(f"{time.strftime('%H:%M:%S')} FAILED {name} (exit {code}, try {self.tries[name]})",
                      flush=True)
                if self.tries[name] >= MAX_TRIES:
                    (FAILED / name).write_text(f"exit {code}\n")
        return finished

    def hold(self, stopping):
        """Pause: training saves a checkpoint and exits; other jobs freeze (or end, when stopping)."""
        for name, job in self.running.items():
            if job["asked_stop"]:
                continue
            if name.startswith("train:") and job["run"]:
                (RUN_DIR / job["run"]).mkdir(parents=True, exist_ok=True)   # paused before its folder existed
                (RUN_DIR / job["run"] / "control").write_text("q\n")   # RoyaleLearn: stop after this update
                job["asked_stop"] = True
            elif stopping or name == "speedtest":
                signal_group(job["pid"], signal.SIGCONT)
                signal_group(job["pid"], signal.SIGTERM)
                job["asked_stop"] = True
            elif not job["frozen"]:
                signal_group(job["pid"], signal.SIGSTOP)
                job["frozen"] = True

    def thaw(self):
        for job in self.running.values():
            if job["frozen"]:
                signal_group(job["pid"], signal.SIGCONT)
                job["frozen"] = False

    def save_state(self, tasks, share, slots, paused):
        STATE.write_text(json.dumps({
            "time": time.strftime("%Y-%m-%d %H:%M:%S"), "paused": paused, "share": share, "gpu_slots": slots,
            "running": sorted(self.running), "done": sum(done(t.name) for t in tasks),
            "pending": sum(not done(t.name) and not failed(t.name) and t.name not in self.running for t in tasks),
            "failed": sorted(p.name for p in FAILED.iterdir()),
            "jobs": {n: {"pid": j["pid"], "kind": j["kind"], "frozen": j["frozen"], "run": j["run"],
                         "gpu_mb": j["gpu_mb"], "big": j.get("big", False)}
                     for n, j in self.running.items()},
        }, indent=1))

    def step(self, dry=False):
        share = read_share()
        n = max(2, round(TOTAL_CORES * share / 100))
        cores = set(range(TOTAL_CORES - n, TOTAL_CORES))
        slots, slots_untested = self.slots(n)
        nice = read_nice()
        if nice != self.nice and not dry:
            for job in self.running.values():
                renice(job["pid"], nice)
            self.nice = nice
        if cores != self.cores and not dry:
            for job in self.running.values():
                pin(job["pid"], cores)
            self.cores = cores
        tasks = plan()
        stopping, paused = STOP.exists(), PAUSED.exists()
        if stopping or paused:
            if not dry:
                self.hold(stopping)
        else:
            if not dry:
                self.thaw()
            gpu_jobs = [j for j in self.running.values() if j["kind"] == "gpu"]
            exclusive = any(j["task"] is not None and j["task"].exclusive for j in gpu_jobs) or \
                "speedtest" in self.running
            cpu_busy = any(j["kind"] == "cpu" for j in self.running.values())
            ram_ok = free_ram_gb() >= MIN_FREE_RAM_GB
            # A job's memory use rises and falls (a copying job: 7-12 GB), so a reading of free memory can come
            # at a low moment. Budget instead: the card, minus other people's use, minus our jobs' known needs.
            ours = group_pids({j["pid"] for j in self.running.values()})
            gpu_free = gpu_total_mb() - gpu_used_by_others_mb(ours) - \
                sum(j["gpu_mb"] for j in self.running.values())
            for task in tasks:
                if done(task.name) or failed(task.name) or task.name in self.running:
                    continue
                if not all(done(d) for d in task.deps):
                    continue
                if task.kind == "gpu":
                    if exclusive or not ram_ok:
                        continue
                    if task.exclusive:
                        if gpu_jobs or slots_untested < 1 or n < CORES_PER_RUN:
                            continue
                    elif len(gpu_jobs) >= slots or gpu_free < task.gpu_mb:
                        continue
                    elif task.big and PLAN == "v3" and \
                            sum(1 for j in gpu_jobs if j.get("big")) >= MAX_BIG_JOBS:
                        continue
                    procs = 0
                elif task.kind == "cpu":
                    if cpu_busy or not ram_ok:
                        continue
                    procs = max(2, min(16, n - CORES_PER_RUN * len(gpu_jobs)))
                else:
                    procs = 1
                if dry:
                    print(f"would start: {task.name}")
                else:
                    self.launch(task, cores, procs, slots_untested)
                fake = {"kind": task.kind, "task": task, "big": task.big}
                if task.kind == "gpu":
                    gpu_jobs.append(fake)
                    gpu_free -= task.gpu_mb
                    exclusive = exclusive or task.exclusive
                elif task.kind == "cpu":
                    cpu_busy = True
        if not dry:
            self.save_state(tasks, share, slots, paused or stopping)
        return tasks, stopping

    def main(self):
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} v2 driver started (pid {os.getpid()})", flush=True)
        last_report = 0.0
        while True:
            finished = self.reap()
            tasks, stopping = self.step()
            if finished or time.time() - last_report > 600:
                subprocess.run([PY, "v2_report.py"], cwd=HERE)
                last_report = time.time()
            if stopping and not self.running:
                STOP.unlink(missing_ok=True)
                print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} stopped; start again with: bash ctl.sh start",
                      flush=True)
                return
            if all(done(t.name) or failed(t.name) for t in tasks) and not self.running:
                print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} every task finished", flush=True)
                subprocess.run([PY, "v2_report.py"], cwd=HERE)
                return
            time.sleep(TICK)


if __name__ == "__main__":
    driver = Driver()
    if "--dry" in sys.argv:
        tasks, _ = driver.step(dry=True)
        for t in tasks:
            status = "done" if done(t.name) else "FAILED" if failed(t.name) else "waiting"
            print(f"{status:8} {t.kind:5} {t.name:40} needs {', '.join(t.deps) or '-'}")
    else:
        driver.main()
