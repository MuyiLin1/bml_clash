"""Give each method the same search budget, then test its best strategy once."""

from dataclasses import dataclass

import numpy as np

from .proposals import METHODS, Observation, propose


@dataclass(frozen=True)
class Settings:
    seed: int = 42
    rounds: int = 4
    batch: int = 8
    search_seed: int = 100_000
    test_seed: int = 900_000


def run(evaluator, settings: Settings):
    """Yield one record per candidate and one per final policy, in run order."""
    winners = {"actor": np.zeros(2)}
    for method in METHODS:
        # Reset for each method so the 2D searches start at identical points.
        rng = np.random.default_rng(settings.seed)
        history = []
        for round_number in range(1, settings.rounds + 1):
            batch = propose(method, rng, history, settings.batch)
            for strategy in batch:
                outcomes = evaluator.evaluate(strategy, settings.search_seed, final=False)
                score = float(outcomes.mean())
                history.append(Observation(strategy, score))
                yield {
                    "mode": evaluator.mode, "stage": "search", "method": method,
                    "round": round_number, "z": strategy.tolist(),
                    "score": score, "games": len(outcomes),
                }
        # In a tie, keep the first strategy to reach the best score.
        winners[method] = max(history, key=lambda row: row.score).strategy

    # Freeze every selection before any method sees the test opponent.
    for method, strategy in winners.items():
        outcomes = evaluator.evaluate(strategy, settings.test_seed, final=True)
        if method == "actor":
            baseline = outcomes
        names = evaluator.deck_names
        by_deck = None
        if names:
            by_deck = outcomes.reshape(len(names), -1).mean(axis=1).tolist()
        yield {
            "mode": evaluator.mode, "stage": "test" if names else "synthetic_test",
            "method": method, "z": strategy.tolist(), "score": float(outcomes.mean()),
            "delta": float((outcomes - baseline).mean()), "games": len(outcomes),
            "deck_names": names, "by_deck": by_deck,
            "outcomes": outcomes.tolist() if names else None,
        }
