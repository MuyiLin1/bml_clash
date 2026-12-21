"""Opponent selection and backward training are independent of strategy search."""

import numpy as np

from .learning import fit_value, tensor, update

NEUTRAL = [0.5, 0.5]


class DeckBandit:
    def __init__(self, arena):
        self.names = list(arena.decks)
        vectors = np.stack([arena.encoder.deck(deck) for deck in arena.decks.values()])
        normalized = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        self.similarity = normalized @ normalized.T
        self.progress = np.zeros(len(vectors))
        self.count = np.zeros(len(vectors))

    def pick(self, rng):
        """Share estimated progress across similar decks, retain 15% uniform play."""
        scores = self.similarity @ self.progress / self.similarity.sum(1)
        scores += np.sqrt(np.log(2 + self.count.sum()) / (1 + self.count))
        weights = np.exp(3 * (scores - scores.max()))
        p = 0.85 * weights / weights.sum() + 0.15 / len(weights)
        return str(rng.choice(self.names, p=p))

    def observe(self, name, gain):
        index = self.names.index(name)
        self.progress[index] += 0.3 * (gain - self.progress[index])
        self.count[index] += 1


def backward(arena, games, actor, critics, seed, natural):
    """Start from the last available 30-second boundary and move back to the start.

    Train on one segment per saved match. The next segment's value at the actual
    reached position supplies the target when the battle hasn't ended yet.
    """
    report = []
    later = None
    latest = max(tick for game in games for tick in game.boundaries)
    for start in range(latest, -1, -600):
        states, segments = [], []
        for index, game in enumerate(games):
            if start not in game.boundaries:
                continue
            snapshot, state = game.boundaries[start]
            segment = arena.play(
                game.deck,
                seed + index + start,
                game.blue,
                actor.policy(NEUTRAL),
                snapshot=snapshot,
                stop=start + 600 if later is not None else None,
                continuation=lambda x, later=later: later(tensor(x)).detach().sigmoid().item(),
            )
            states.append(state)
            segments.append(segment)
        update(actor, segments, NEUTRAL, critics, natural)
        targets = tensor([g.outcome for g in segments])
        later = fit_value(tensor(states), targets)
        report.append(
            {
                "start_seconds": start / 20,
                "games": len(segments),
                "mean_target": float(targets.mean()),
            }
        )
    return report


def practice(arena, actor, critics, rounds, seed, natural, explore):
    """Measure progress on identical before/after battle seeds outside training."""
    bandit = DeckBandit(arena)
    rng = np.random.default_rng(seed)
    history = []
    for i in range(rounds):
        deck = bandit.pick(rng)
        test_seed = seed + i * 10

        def score(deck=deck, test_seed=test_seed):
            return np.mean(
                [
                    arena.play(deck, test_seed, side, actor.policy(NEUTRAL), keep=False).outcome
                    for side in (True, False)
                ]
            )

        before = score()
        # Use uncertainty for exploration only. Keep the behavior probabilities
        # for the actual tilted policy when computing the importance ratio.
        policy = actor.policy(NEUTRAL, critics if explore else (), explore)
        batch = [arena.play(deck, test_seed + 1, side, policy) for side in (True, False)]
        update(actor, batch, NEUTRAL, critics, natural, exploration=explore)
        gain = float(score() - before)
        bandit.observe(deck, gain)
        history.append({"deck": deck, "paired_progress": gain})
    return history
