"""Decide which of two independently sampled legal moves to use."""

import numpy as np

WAIT = 0  # RoyaleGym's no-op action, also used in hog26/v2_lookahead.py.


def choose_action(actor: int, clone: int, strategy: np.ndarray, rng: np.random.Generator) -> int:
    """Use one probability for play vs wait and another for two different plays."""
    if actor == clone:
        return actor

    timing_probability, play_probability = strategy
    if WAIT in (actor, clone):
        follow_clone = timing_probability
    else:
        # Includes different placements of the same card.
        follow_clone = play_probability

    return clone if rng.random() < follow_clone else actor
