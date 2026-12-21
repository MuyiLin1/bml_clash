"""A small two-peak objective for testing without any game dependencies."""

import numpy as np


class Demo:
    mode = "synthetic"
    deck_names = None

    def evaluate(self, strategy: np.ndarray, seed: int, final: bool) -> np.ndarray:
        """Return 96 simulated coin flips with a strategy-dependent win chance."""
        centers = np.array([[0.2, 0.78], [0.83, 0.32]])
        heights = np.array([0.34, 0.42])
        squared_distances = ((centers - strategy) ** 2).sum(axis=1)
        probability = 0.38 + max(heights * np.exp(-squared_distances / 0.045))
        # The caller supplies a different seed for the final comparison.
        return (np.random.default_rng(seed).random(96) < probability).astype(float)
