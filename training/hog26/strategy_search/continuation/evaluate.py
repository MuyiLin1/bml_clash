"""Fixed-seed, full-game evaluation of exported actors using both seats on every deck."""

import argparse
import json
from pathlib import Path

import msgspec
import numpy as np
import torch
from royalegym import make_env
from royalelearn import config as cfg
from royalelearn.api.rollout import EnvSpec
from royalelearn.learn.nets import build_actor
from safetensors.torch import load_file

from .model import HOG, batch


def load(path, device):
    record = json.loads((path / "policy.json").read_text())
    actor = build_actor(
        msgspec.convert(record["env_spec"], EnvSpec),
        msgspec.convert(record["net"], cfg.NetConfig),
    )
    actor.load_state_dict(
        {
            k.removeprefix("actor."): v
            for k, v in load_file(path / "actor.safetensors").items()
        }
    )
    return actor.eval().to(device)


@torch.inference_mode()
def play(actor, ruler, decks, seed, device):
    """Match random draws by deck, step and role even as other games finish."""
    games = []
    results = []
    try:
        for row in decks:
            for blue in (True, False):
                pair = [HOG, row["deck"]]
                env = make_env(deck=pair if blue else pair[::-1])
                games.append(env)
                results.append({"deck": row["archetype"], "blue": blue, "seed": seed})
        states = {i: e.reset(seed=seed)[0] for i, e in enumerate(games)}
        rng = np.random.default_rng(seed)
        while states:
            uniforms = rng.random((2, len(decks)))
            moves = {i: {} for i in states}
            for side, network in enumerate((actor, ruler)):
                seats = [
                    "blue" if results[i]["blue"] != bool(side) else "red"
                    for i in states
                ]
                obs = batch(
                    [s[seat] for s, seat in zip(states.values(), seats)], device
                )
                logits = network(obs).masked_fill(~obs.mask, -torch.inf)
                cdf = logits.double().softmax(-1).cumsum(1)
                u = torch.as_tensor(
                    [uniforms[side, i // 2] for i in states], device=device
                )
                actions = (cdf > u[:, None]).long().argmax(1).tolist()
                for i, seat, a in zip(states, seats, actions):
                    moves[i][seat] = a
            for i in list(states):
                env = games[i]
                states[i], _, _, trunc, _ = env.step(moves[i])
                if any(trunc.values()):
                    raise RuntimeError("Truncated game")
                if not env.agents:
                    win = env.battle_state.winner
                    results[i]["score"] = (
                        0.5
                        if win not in (0, 1)
                        else float(win == int(not results[i]["blue"]))
                    )
                    del states[i]
    finally:
        for env in games:
            env.close()
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("decks", "ruler", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--seed", type=int, default=3500421)
    p.add_argument("--pairs", type=int, default=1)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("actors", type=Path, nargs="+")
    args = p.parse_args()
    if args.pairs < 1:
        p.error("Use at least one pair")
    torch.set_num_threads(1)
    ruler = load(args.ruler, args.device)
    decks = json.loads(args.decks.read_text())["field"]
    with args.out.open("x") as out:
        for path in args.actors:
            actor = load(path, args.device)
            for seed in range(args.seed, args.seed + args.pairs):
                games = play(actor, ruler, decks, seed, args.device)
                print(
                    json.dumps({"actor": str(path), "games": games}), file=out, flush=True
                )
                print(
                    path, seed, sum(g["score"] for g in games), len(games), flush=True
                )


if __name__ == "__main__":
    main()
