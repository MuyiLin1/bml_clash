"""Time proposal search on identical cached data, alternating the method order."""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from .model import V3, demonstrations
from .optimize import step
from .rollout import Pool


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("actor", "pair", "demos", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--repeats", type=int, default=6)
    a = p.parse_args()
    torch.set_num_threads(1)
    model = V3(a.actor, a.pair, a.device)
    original = parameters_to_vector(model.actor.head.parameters()).detach().clone()
    pool = Pool(4, 712)
    try:
        rows = pool.collect(model, 32)
    finally:
        pool.close()
    obs, target = demonstrations(a.demos, 128, 712, a.device)
    with torch.no_grad():
        demo = obs, model.actor.trunk(obs), target

    def clock():
        if a.device == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter()

    with a.out.open("x") as file:
        for i in range(-1, a.repeats):
            methods = ["random", "flow"]
            if i % 2:
                methods.reverse()
            for method in methods:
                vector_to_parameters(original.clone(), model.actor.head.parameters())
                torch.manual_seed(712 + i)
                start = clock()
                result = step(model, rows, demo, method, 0.01, 0.005, 8, 712 + i)
                elapsed = clock() - start
                if i >= 0:
                    print(
                        json.dumps(
                            {
                                "method": method,
                                "repeat": i,
                                "seconds": elapsed,
                                "gain": result["screen_gain"],
                            }
                        ),
                        file=file,
                        flush=True,
                    )


if __name__ == "__main__":
    main()
