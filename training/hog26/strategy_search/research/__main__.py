"""Run a training study or compare optimizers on a fixed panel."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from .actions import imitate
from .arena import Arena, gate
from .curriculum import NEUTRAL, backward, practice
from .diagnostics import local_game, paired_interval
from .learning import Selector, feature_study, landscape, learn_critics, replay_fit
from .optimization.search import METHODS, search


def detailed_moves(turn):
    return dict(zip(("actor", "clone"), turn.labels))


def train(args, arena):
    """Collect whole games, branch, learn preferences, rehearse segments, then fine-tune."""
    rng = np.random.default_rng(args.seed)
    games, validation, samples, puzzles = [], [], [], []
    decks = list(arena.decks)
    for index in range(args.games):
        deck = decks[index % len(decks)]
        # Alternate the starting side on every pass through the deck list.
        cycle, position = divmod(index, len(decks))
        blue = (cycle + position) % 2 == 0
        game = arena.play(deck, args.seed + index, blue, lambda d: 0.5, capture=True, record=True)
        validation.append(
            arena.play(
                deck, args.seed + index + 100000, blue, lambda d: 0.5, keep=True, record=True
            )
        )
        games.append(game)
        # Sample without replacement within each match to avoid over-counting long games.
        selected = rng.choice(len(game.turns), min(args.branches, len(game.turns)), replace=False)
        for j in selected:
            turn = game.turns[j]
            seed = args.seed + 200000 + len(samples) * args.repeats
            pair = arena.branch(game, turn, lambda d: 0.5, args.repeats, seed)
            samples.append((index, turn, pair))
            d = turn.decision
            puzzles.append(
                {
                    "moves": detailed_moves(turn),
                    "deck": deck,
                    "blue": blue,
                    "source_seed": game.seed,
                    "branch_seed": seed,
                    "seconds": turn.tick / 20,
                    "kind": d.kind,
                    "actor": d.actor,
                    "clone": d.clone,
                    "scores": pair.tolist(),
                    "clone_gain": float((pair[:, 1] - pair[:, 0]).mean()),
                }
            )
        print(
            f"Collected {index + 1}/{args.games} games and {len(samples)} branch pairs", flush=True
        )
    if not samples or not any(g.turns for g in validation):
        raise ValueError("Need disagreements in training and validation. Try different policies.")
    actor = Selector(len(samples[0][1].decision.inputs))
    initial = deepcopy(actor)
    report = {
        "features": feature_study(games, validation, arena.encoder.ends),
        "examples": sorted(puzzles, key=lambda p: -abs(p["clone_gain"])),
    }
    if args.matrix:
        # Use a point where both sides can choose, even if the random branch
        # sample happened to contain only states where the opponent must wait.
        for index, turn in (
            (i, t) for i, g in enumerate(games) for t in reversed(g.turns) if t.reply_available
        ):
            matrix = local_game(arena, games[index], turn, args.repeats, args.seed + 600000)
            if matrix is not None:
                report["local_game"] = dict(matrix, seconds=turn.tick / 20, deck=games[index].deck)
                break
        else:
            report["local_game"] = None
    factored, report["imitation"] = imitate(games, validation)
    critics = learn_critics(samples)
    replay_fit(actor, samples, augment=args.mirror)
    if args.backward:
        report["segments"] = backward(
            arena, games, actor, critics, args.seed + 400000, args.natural
        )
    report["practice"] = practice(
        arena, actor, critics, args.rounds, args.seed + 500000, args.natural, args.explore
    )
    report["interpolation_bce"] = landscape(initial, actor, validation)
    torch.save(
        {
            "factored": factored.state_dict(),
            "selector": actor.state_dict(),
            "critics": [c.state_dict() for c in critics],
            "width": len(samples[0][1].decision.inputs),
            "cards": arena.encoder.names,
            "actors": [args.actor, args.clone],
        },
        args.out / "models.pt",
    )
    return report


def compare(args, arena):
    model = None
    if args.model:
        saved = torch.load(args.model, map_location="cpu", weights_only=True)
        if saved["cards"] != arena.encoder.names or saved["actors"] != [args.actor, args.clone]:
            raise ValueError("Use the same card vocabulary, actor and clone as in training")
        model = Selector(saved["width"])
        model.load_state_dict(saved["selector"])
        model.eval()

    def policy(z):
        return model.policy(z) if model is not None else lambda d: gate(d, z)

    def objective(z):
        return arena.panel(policy(z), args.pairs, args.seed + 1000000).mean(axis=(1, 2))

    winners = {"actor": None, "fixed": NEUTRAL}
    if args.selector_only:
        # Separate the effect of mixing from the effect of training the selector.
        winners = {"actor": None, "untrained": NEUTRAL, "trained": NEUTRAL}
    report = {"decks": list(arena.decks), "search": {}, "test": {}}
    for method in args.methods:
        history = search(
            objective, method, args.seed, args.budget, args.dim, args.batch, args.patience
        )
        winners[method] = max(history, key=lambda t: t.score).z
        report["search"][method] = [dict(vars(t), z=t.z.tolist()) for t in history]
        print(f"Completed {method}", flush=True)
    # Select every winner before opening the final panel.
    for method, z in winners.items():
        if method == "actor":

            def chooser(d):
                return 0.0
        elif method == "untrained":

            def chooser(d):
                return 0.5
        else:
            chooser = policy(z)
        results = arena.panel(chooser, args.test_pairs, args.seed + 2000000, final=True)
        if method == "actor":
            baseline = results
        report["test"][method] = {
            "z": None if z is None else list(map(float, z)),
            "by_deck": results.mean(axis=(0, 2)).tolist(),
            "score": float(results.mean()),
            "delta": float((results - baseline).mean()),
            "interval": paired_interval(results, baseline, args.seed),
            "outcomes": results.tolist(),
        }
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["train", "compare"])
    p.add_argument("--out", type=Path, required=True, help="A new directory for this run")
    p.add_argument("--decks", help="Optional field/decks.json path")
    for key, value in {
        "actor": "push",
        "clone": "patient",
        "field": "defend",
        "ruler": "patient",
    }.items():
        p.add_argument("--" + key, default=value, help="Scripted player name or checkpoint folder")
    for key, value in {
        "seed": 42,
        "games": 4,
        "branches": 2,
        "repeats": 2,
        "rounds": 1,
        "budget": 8,
        "batch": 2,
        "pairs": 1,
        "test_pairs": 2,
        "patience": 2,
    }.items():
        p.add_argument("--" + key.replace("_", "-"), default=value, type=int)
    p.add_argument("--matrix", action="store_true")
    p.add_argument("--mirror", action="store_true")
    p.add_argument("--natural", action="store_true")
    p.add_argument("--backward", action="store_true")
    p.add_argument("--explore", type=float, default=0.5)
    p.add_argument("--dim", type=int, choices=[2, 4, 8, 16], default=8)
    methods = p.add_mutually_exclusive_group()
    methods.add_argument(
        "--selector-only",
        action="store_true",
        help="Compare actor, untrained 50/50 mix and trained selector without strategy search",
    )
    methods.add_argument("--methods", nargs="+", choices=METHODS, default=["random", "flow-gd"])
    p.add_argument("--model", type=Path)
    args = p.parse_args()
    if (
        min(
            args.games,
            args.branches,
            args.repeats,
            args.pairs,
            args.test_pairs,
            args.budget,
            args.batch,
            args.patience,
        )
        < 1
        or min(args.explore, args.seed, args.rounds) < 0
    ):
        p.error("Counts must be positive. Seed, exploration and rounds may be zero.")
    if (
        max(
            args.games,
            args.games * args.branches * args.repeats,
            args.rounds * 10,
            args.pairs,
            args.test_pairs,
        )
        >= 100000
    ):
        p.error("Use smaller runs to keep the random seed ranges disjoint.")
    if args.selector_only:
        if args.mode != "compare" or not args.model:
            p.error("--selector-only requires compare and --model")
        args.methods = []
    if args.mode == "train" and args.model:
        p.error("--model is for compare only")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    arena = Arena(args.actor, args.clone, args.field, args.ruler, args.decks)
    args.out.mkdir(parents=True, exist_ok=False)
    report = train(args, arena) if args.mode == "train" else compare(args, arena)
    report["config"] = vars(args)
    (args.out / "report.json").write_text(
        json.dumps(report, indent=2, default=str, allow_nan=False)
    )
    print(args.out / "report.json")


if __name__ == "__main__":
    main()
