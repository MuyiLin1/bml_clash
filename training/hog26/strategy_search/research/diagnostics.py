"""Small exact games, paired score intervals and spatial tracking checks."""

import numpy as np
from scipy.optimize import linear_sum_assignment, linprog


def equilibrium(payoffs):
    """Maximize our guaranteed score against every pure opponent reply."""
    matrix = np.asarray(payoffs, dtype=float)
    rows, cols = matrix.shape
    result = linprog(
        np.r_[np.zeros(rows), -1],
        A_ub=np.column_stack([-matrix.T, np.ones(cols)]),
        b_ub=np.zeros(cols),
        A_eq=[np.r_[np.ones(rows), 0]],
        b_eq=[1],
        bounds=[(0, 1)] * rows + [(None, None)],
    )
    if not result.success:
        raise ValueError(result.message)
    return result.x[:-1], result.x[-1]


def paired_interval(outcomes, baseline, seed):
    """Resample whole seed blocks, preserving both seats and all decks."""
    if outcomes.shape != baseline.shape:
        raise ValueError("Expected identical battle panels")
    delta = (outcomes - baseline).mean(axis=(1, 2))
    if len(delta) < 2:
        return None
    bootstrap = np.random.default_rng(seed).choice(delta, size=(2000, len(delta)))
    return np.quantile(bootstrap.mean(1), [0.025, 0.975]).tolist()


def associate(previous, detections, travel):
    """Match (class, side, x, y) by minimum distance with gated dummy assignments."""
    if not previous or not detections:
        return []
    before, after = np.asarray(previous), np.asarray(detections)
    dist = np.linalg.norm(before[:, None, 2:] - after[None, :, 2:], axis=2)
    allowed = (before[:, None, :2] == after[None, :, :2]).all(2) & (dist <= travel)
    dummy = (1 + travel) * (len(previous) + 1)
    costs = np.c_[
        np.where(allowed, dist, 2 * dummy), np.full((len(previous), len(previous)), dummy)
    ]
    return [(int(i), int(j)) for i, j in zip(*linear_sum_assignment(costs)) if j < len(after)]


def local_game(arena, episode, turn, repeats, seed):
    """Simulate both first actions against waiting and one legal opponent reply.

    This is an offline, full-snapshot diagnostic. An opponent's legal moves
    must never be used as features for the deployed policy.
    """
    from royalegym import make_env

    from .arena import HOG

    decks = [HOG, arena.decks[episode.deck]]
    env = make_env(deck=decks if episode.blue else decks[::-1])
    try:
        obs, _ = env.reset(seed=seed, options={"snapshot": turn.snapshot})
        other = "red" if episode.blue else "blue"
        plays = np.flatnonzero(obs[other]["action_mask"][1:]) + 1
        if not len(plays):
            return None
        replies = [0, int(plays[len(plays) // 2])]
    finally:
        env.close()
    actions = [turn.decision.actor, turn.decision.clone]
    table = np.zeros((2, 2))
    for i, action in enumerate(actions):
        for j, reply in enumerate(replies):
            table[i, j] = np.mean(
                [
                    arena.play(
                        episode.deck,
                        seed + k,
                        episode.blue,
                        lambda d: 0.5,
                        keep=False,
                        snapshot=turn.snapshot,
                        forced=action,
                        reply=reply,
                    ).outcome
                    for k in range(repeats)
                ]
            )
    mixture, value = equilibrium(table)
    return {
        "actions": actions,
        "replies": replies,
        "payoffs": table.tolist(),
        "maximin": mixture.tolist(),
        "value": float(value),
    }
