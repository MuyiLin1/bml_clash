"""Continue a frozen V3 export with short self-play and optional replay guidance."""

import argparse
import json
import time
from pathlib import Path

import torch
from royalelearn import Learner

from .model import V3, demonstrations, digest
from .optimize import step
from .rollout import Pool


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("actor", "pair", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--demos", type=Path)
    p.add_argument(
        "--method", choices=["ppo", "guided", "random", "flow"], required=True
    )
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    for name, value in {
        "games": 4, "horizon": 32, "updates": 2, "budget": 8, "seed": 712, "examples": 128
    }.items():
        p.add_argument("--" + name, type=int, default=value)
    p.add_argument("--radius", type=float, default=0.01)
    p.add_argument("--kl", type=float, default=0.005)
    a = p.parse_args()
    if (
        a.games < 2
        or a.games % 2
        or a.budget < 4
        or min(a.horizon, a.updates, a.examples, a.kl, a.radius) <= 0
    ):
        p.error("Use even games >=2, budget >=4 and positive sizes")
    if a.method != "ppo" and not a.demos:
        p.error("Replay-guided methods require --demos")
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    model = V3(a.actor, a.pair, a.device)
    original = digest(a.actor / "actor.safetensors")
    a.out.mkdir(parents=True, exist_ok=False)
    pool = Pool(a.games, a.seed)
    log = []
    start = time.monotonic()
    try:
        for i in range(a.updates):
            t = time.monotonic()
            rows = pool.collect(model, a.horizon)
            collected = time.monotonic()
            demo = None
            if a.method != "ppo":
                obs, target = demonstrations(a.demos, a.examples, a.seed + i, a.device)
                with torch.no_grad():
                    demo = obs, model.actor.trunk(obs), target
            prepared = time.monotonic()
            stats = step(
                model, rows, demo, a.method, a.radius, a.kl, a.budget, a.seed + i
            )
            stats.update(
                update=i,
                rollout_seconds=collected - t,
                demonstration_seconds=prepared - collected,
                optimization_seconds=time.monotonic() - prepared,
                demo_plays=int((target != 0).sum()) if demo else 0,
            )
            log.append(stats)
            print(json.dumps(stats, allow_nan=False), flush=True)
    finally:
        pool.close()
    elapsed = time.monotonic() - start
    model.export(a.out / "candidate")
    Learner.load_policy(a.out / "candidate")
    if digest(a.actor / "actor.safetensors") != original:
        raise RuntimeError("Source checkpoint changed during the run")
    report = {
        "config": vars(a),
        "source_sha256": original,
        "seconds": elapsed,
        "decisions": 2 * a.games * a.horizon * a.updates,
        "updates": log,
    }
    (a.out / "report.json").write_text(
        json.dumps(report, default=str, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
