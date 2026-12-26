"""How much does low-rank reconstruction of V3's last board features change play?"""

import argparse
import json
from pathlib import Path

import torch

from .model import V3, distribution, subset
from .rollout import Pool


@torch.no_grad()
def probe(model, games, horizon, seed, batch=32):
    pool = Pool(games, seed)
    try:
        obs, _, log, _, _ = pool.collect(model, horizon, cache_features=False)
    finally:
        pool.close()
    # Alternate whole matches. The two seats of a match are never split.
    ids = torch.arange(len(log), device=model.device)
    fit = ids % 4 < 2
    width = model.config.channels
    total = torch.zeros(width, device=model.device, dtype=torch.float64)
    gram = torch.zeros(width, width, device=model.device, dtype=torch.float64)
    count = 0
    for i in ids[fit].split(batch):
        h = model.actor.trunk(subset(obs, i)).movedim(1, -1).reshape(-1, width).double()
        total += h.sum(0)
        gram += h.T @ h
        count += len(h)
    mean = total / count
    _, axes = torch.linalg.eigh(gram / count - mean.outer(mean))
    ranks = sorted({min(k, width) for k in (16, 32, 64, 96, width)})
    results = []
    for k in ranks:
        u = axes[:, -k:]
        error = energy = kl = choices = flips = 0
        for i in ids[~fit].split(batch):
            x = subset(obs, i)
            h = model.actor.trunk(x).movedim(1, -1).double() - mean
            reconstructed = (h @ u) @ u.T
            error += (h - reconstructed).square().sum().item()
            energy += h.square().sum().item()
            features = (reconstructed + mean).float().movedim(-1, 1).contiguous()
            q = distribution(model.actor.head, features, x)
            # Forced waits would make even a broken policy appear accurate.
            active = x.mask.sum(1) > 1
            choices += int(active.sum())
            kl += float((log[i].exp() * (log[i] - q)).sum(1)[active].sum())
            flips += int(((log[i].argmax(1) != q.argmax(1)) & active).sum())
        results.append(
            {
                "rank": k,
                "retained": 1 - error / energy if energy else None,
                "choices": choices,
                "mean_kl": kl / choices if choices else None,
                "changed_moves": flips,
            }
        )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("actor", "pair", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--seed", type=int, default=431)
    p.add_argument("--games", type=int, default=8)
    p.add_argument("--horizon", type=int, default=128)
    a = p.parse_args()
    if a.games < 2 or a.games % 2 or a.horizon < 1:
        p.error("Use even games >= 2 and positive horizon")
    torch.set_num_threads(1)
    model = V3(a.actor, a.pair, a.device)
    results = probe(model, a.games, a.horizon, a.seed)
    with a.out.open("x") as out:
        json.dump({"config": vars(a), "results": results}, out, default=str, indent=2)
    print(results)
