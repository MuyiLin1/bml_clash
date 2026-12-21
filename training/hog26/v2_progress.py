"""A short progress view: which stage the plan is at, and how far along each running job is.

usage: bash ctl.sh progress        (or: python v2_progress.py)
"""
import json
import re
import time
from pathlib import Path

from v2_config import (CONTINUED_FROM_V2, DONE_DIR, EVAL_DIR, LADDER, PLAN, RUN_DIR, STAGE_2A_STEPS, V2,
                       mlabel, run_dir, run_name)

UPDATE = re.compile(r"^update\s+\d+\s+steps\s+([\d,]+).*?(\d+)\s+s$")
EPOCH = re.compile(r"^epoch (\d+)/(\d+): .*?(?:at most (.+) more)?$")
STAGES = [
    ("decide:2c", "2d: extra random starts of the best recipe + the champion run (until it stops improving)"),
    ("decide:2b", "2c: combinations of the helpful changes, to 40M steps"),
    ("decide:2a", "2b: each change on its own (leash, towers, batch, explore), 20M steps each"),
]


def done(name):
    return (DONE_DIR / name).exists()


def hours(seconds):
    return f"{seconds / 3600:.1f} h" if seconds >= 3600 else f"{seconds / 60:.0f} min"


def train_line(task, log):
    """Steps so far, speed and time left for a running training chunk."""
    run, target = task.split(":", 1)[1].split("@")
    unit = 1_000_000 if target.endswith("M") else 1000
    target = int(target[:-1]) * unit
    rows = [(int(m.group(1).replace(",", "")), int(m.group(2)))
            for m in map(UPDATE.match, log.read_text(errors="ignore").splitlines()) if m]
    if len(rows) < 3:
        return f"{run:28} starting up (to {target / 1e6:g}M)"
    window = rows[-60:]
    rate = (window[-1][0] - window[0][0]) / max(1, sum(s for _, s in window[1:]))
    steps = rows[-1][0]
    left = (target - steps) / rate if rate > 0 else 0
    return (f"{run:28} {steps / 1e6:6.2f}M of {target / 1e6:g}M ({100 * steps / target:3.0f}%)  "
            f"{rate:5.0f} steps/s  ~{hours(left)} left in this chunk")


def other_line(task, log):
    lines = log.read_text(errors="ignore").splitlines()
    epochs = [m for m in map(EPOCH.match, lines) if m]
    if epochs:
        e = epochs[-1]
        more = f", at most {e.group(3)} more" if e.group(3) else ""
        return f"{task:28} epoch {e.group(1)}/{e.group(2)}{more}"
    return f"{task:28} running"


V3_STAGES = [
    ("decide:3c", "champion: best size + recipe, 3 seeds to 40M, then seed 0 until it stops improving"),
    ("decide:3b", "XS recipe chosen; waiting for lane 1 (S and M) to finish to pick the champion's size"),
    ("decide:3a", "lane 2 combinations on XS (lanes 1 and 3 continue)"),
]


def curve(run):
    points = []
    folder = run_dir(run) / "at"
    for path in sorted(folder.glob("*")) if folder.is_dir() else []:
        e = EVAL_DIR / f"{run}@{path.name}.json"
        if e.is_file():
            points.append(f"{path.name} {100 * json.loads(e.read_text())['field_score']:.0f}")
    return "  ".join(points)


def running(state):
    print("\nrunning now:")
    for task in state.get("running", []):
        log = V2 / "logs" / f"{task}.log"
        if not log.is_file():
            print(f"  {task}")
        elif task.startswith("train:"):
            print("  train " + train_line(task, log))
        else:
            print("  " + other_line(task, log))
    for task in state.get("failed", []):
        print(f"  FAILED {task}: see {V2}/logs/{task}.log")


def v3(state):
    stage = next((text for name, text in V3_STAGES if done(name)), None) or \
        "lanes: 1 = S and M with bigger batches (GPU), 2 = XS batch/learning-rate/frozen-opponent tests, 3 = lookahead"
    print("stage:", stage)
    print("\nruns (field avg win % at each saved point; v2's best recipe reached 61-67% at 40M):")
    runs = sorted({p.name for p in RUN_DIR.glob("*") if p.is_dir()} | set(CONTINUED_FROM_V2))
    for run in runs:
        print(f"  {run:22} {curve(run) or 'started, no score yet'}")
    looks = sorted(EVAL_DIR.glob("lookahead_*.json"))
    if looks:
        print("\nlookahead (field avg win %, without -> with):")
        for path in looks:
            e = json.loads(path.read_text())
            print(f"  {e['label']:28} {100 * e['plain']:.0f} -> {100 * e['lookahead']:.0f}")
    decisions = json.loads((V2 / "decisions.json").read_text()) if (V2 / "decisions.json").is_file() else {}
    for key, text in (("combos3", "lane 2 combinations"), ("xs_recipe", "best XS recipe"),
                      ("champion", "champion"), ("lookahead", "lookahead setting")):
        if key in decisions:
            print(f"{text}: {decisions[key]}")
    running(state)


def main():
    state = json.loads((V2 / "state.json").read_text()) if (V2 / "state.json").is_file() else {}
    print(f"updated {state.get('time', '?')} | {'PAUSED' if state.get('paused') else 'running'} | "
          f"share {state.get('share', 100)}% | tasks done {state.get('done', 0)}, waiting {state.get('pending', 0)}, "
          f"failed {len(state.get('failed', []))}")

    if PLAN == "v3":
        return v3(state)
    stage = next((text for name, text in STAGES if done(name)), None)
    if stage is None:
        clones = [f"clone:{s}:{w}" for s in LADDER if s != "XS" for w in ("pro", "field")]
        built = sum(done(c) for c in clones)
        stage = (f"1 + 2a: building starting bots ({built}/{len(clones)} done) and testing sizes "
                 f"{', '.join(LADDER)} to {STAGE_2A_STEPS / 1e6:g}M steps each")
    print("stage:", stage)

    print("\nsize test (field avg win % after each 5M steps):")
    for size in LADDER:
        run = run_name(size)
        points = []
        for path in sorted((RUN_DIR / run / "at").glob("*")) if (RUN_DIR / run / "at").is_dir() else []:
            e = EVAL_DIR / f"{run}@{path.name}.json"
            if e.is_file():
                points.append(f"{path.name} {100 * json.loads(e.read_text())['field_score']:.0f}")
        print(f"  {run:14} {'  '.join(points) or 'not started'}")

    decisions = json.loads((V2 / "decisions.json").read_text()) if (V2 / "decisions.json").is_file() else {}
    for key, text in (("size", "chosen size"), ("helpful", "helpful changes"), ("best", "best recipe")):
        if key in decisions:
            print(f"{text}: {decisions[key]}")

    print("\nrunning now:")
    for task in state.get("running", []):
        log = V2 / "logs" / f"{task}.log"
        if not log.is_file():
            print(f"  {task}")
        elif task.startswith("train:"):
            print("  train " + train_line(task, log))
        else:
            print("  " + other_line(task, log))
    for task in state.get("failed", []):
        print(f"  FAILED {task}: see runs/v2/logs/{task}.log")


if __name__ == "__main__":
    main()
