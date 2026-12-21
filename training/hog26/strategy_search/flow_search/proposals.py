"""Generate candidate strategies. Only the flow method solves an ODE."""

from dataclasses import dataclass

import numpy as np

METHODS = ("shared", "random", "direct", "flow")


@dataclass
class Observation:
    strategy: np.ndarray
    score: float


@dataclass
class Mixture:
    """One Gaussian per evaluated strategy, in unbounded logit coordinates."""

    centers: np.ndarray
    log_weights: np.ndarray
    spread: float = 0.55

    @classmethod
    def fit(cls, history: list[Observation], beta: float = 8.0):
        # Clipping keeps logit(0) and logit(1) finite at the edges of the square.
        probabilities = np.array([row.strategy for row in history]).clip(0.02, 0.98)
        centers = np.log(probabilities / (1 - probabilities))
        scores = np.array([row.score for row in history])
        return cls(centers, beta * (scores - scores.max()))

    def direct(self, noise: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Draw an exact sample from the fitted mixture for comparison."""
        weights = np.exp(self.log_weights)
        indices = rng.choice(len(weights), len(noise), p=weights / weights.sum())
        return self.centers[indices] + self.spread * noise

    def velocity(self, time: float, positions: np.ndarray) -> np.ndarray:
        """Average component velocities given each sample's current position."""
        # At time zero every component is standard normal. At one each is
        # centered on its own strategy, with standard deviation self.spread.
        radius = 1 - time + time * self.spread
        # Shape (samples, components, 2). Each sample needs its own weights.
        offsets = positions[:, None, :] - time * self.centers
        logits = self.log_weights - (offsets**2).sum(axis=2) / (2 * radius * radius)
        weights = np.exp(logits - logits.max(axis=1, keepdims=True))
        posterior = weights / weights.sum(axis=1, keepdims=True)
        mean_center = posterior @ self.centers
        return (mean_center + (self.spread - 1) * positions) / radius

    def transport(self, noise: np.ndarray, steps: int = 48) -> np.ndarray:
        """Integrate the velocity from 0 to 1 with the midpoint method."""
        positions = noise.copy()
        dt = 1 / steps
        for step in range(steps):
            time = step * dt
            midpoint = positions + 0.5 * dt * self.velocity(time, positions)
            positions += dt * self.velocity(time + 0.5 * dt, midpoint)
        return positions


def propose(method: str, rng: np.random.Generator, history: list[Observation],
            count: int) -> np.ndarray:
    """Return a batch of (timing, play) probabilities, one strategy per row."""
    if method not in METHODS:
        raise ValueError(f"Unknown search method {method!r}")

    if not history or method in ("shared", "random"):
        batch = rng.random((count, 2))
    else:
        mixture = Mixture.fit(history)
        noise = rng.normal(size=(count, 2))
        if method == "direct":
            logits = mixture.direct(noise, rng)
        else:
            logits = mixture.transport(noise)
        batch = 1 / (1 + np.exp(-logits))

    # Retain uniform exploration after the initial round. For batch size one
    # this would replace every learned proposal, so keep the learned sample.
    if history and count > 1:
        batch[0] = rng.random(2)
    if method == "shared":
        batch[:, 1] = batch[:, 0]
    return batch
