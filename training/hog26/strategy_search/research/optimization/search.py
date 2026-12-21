"""A black-box objective takes a strategy and returns paired seed-block scores."""

from dataclasses import dataclass

import numpy as np
import torch

from .flow import Velocity

METHODS = ("random", "ecp", "ecp-gd", "flow", "flow-gd", "flow-noise", "ecp-flow-gd")


@dataclass
class Trial:
    z: np.ndarray
    score: float
    radius: float
    source: str


def pad(z, width):
    if width < len(z):
        raise ValueError("Expansion cannot discard coordinates")
    return np.pad(z, (0, width - len(z)))


def confidence_filter(points, history, scores, radii):
    """Heuristic envelope. Estimated slopes and noisy intervals can fail."""
    distances = torch.cdist(history, history)
    slopes = (scores[:, None] - scores).abs() / distances.clamp_min(1.0e-5)
    slope = max(0.1, float(slopes.max()) * 1.5)
    upper = (scores + radii + slope * torch.cdist(points, history)).amin(dim=1)
    return upper >= (scores - radii).max()


def refine(points, history, scores, flow=None, noise=None):
    """One projected ascent step on a differentiable Gaussian kernel regressor."""
    coordinates = (noise if noise is not None else points).detach().requires_grad_()
    z = flow.sample(coordinates) if noise is not None else coordinates
    distance = (z[:, None, :] - history).square().sum(dim=2)
    predictions = torch.softmax(-distance / 0.25, dim=1) @ scores
    (gradient,) = torch.autograd.grad(predictions.sum(), coordinates)
    with torch.no_grad():
        updated = coordinates + 0.25 * gradient
        if noise is not None:
            return flow.sample(updated)
        updated[:, :2].clamp_(0, 1)
        return updated.clamp(-1, 1)


def search(evaluate, method, seed, budget, max_dim=8, batch=4, patience=2, gain=0.01):
    """Start at d=2. Keep all old observations on the zero-padded subspace."""
    if method not in METHODS or max_dim not in (2, 4, 8, 16) or min(batch, budget, patience) < 1:
        raise ValueError("Invalid method, dimension or budget")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    width = 2
    flow = Velocity(width)
    trials = []
    best, stale = -np.inf, 0
    while len(trials) < budget:
        n = min(batch, budget - len(trials))
        pool = rng.uniform(-1, 1, (max(16, n * 4), width))
        pool[:, :2] = (pool[:, :2] + 1) / 2
        uniform = torch.tensor(pool, dtype=torch.float32)
        points = uniform
        if trials:
            history = torch.tensor(np.stack([pad(t.z, width) for t in trials]), dtype=torch.float32)
            scores = torch.tensor([t.score for t in trials], dtype=torch.float32)
            noise = None
            if "flow" in method:
                flow.fit(history, scores)
                noise = torch.randn_like(uniform)
                with torch.no_grad():
                    points = flow.sample(noise)
            if method.endswith(("gd", "noise")):
                points = refine(
                    points, history, scores, flow, noise if method.endswith("noise") else None
                )
            if "ecp" in method:
                radii = torch.tensor([t.radius for t in trials], dtype=torch.float32)
                points = points[confidence_filter(points, history, scores, radii)]
        # Always reserve exploration and spend exactly the requested number of calls.
        reserve = int(bool(trials) and n > 1)
        accepted = points[: n - reserve]
        missing = n - len(accepted)
        candidates = torch.cat([accepted, uniform[-missing:]]) if missing else accepted
        for i, z in enumerate(candidates.numpy()):
            blocks = np.asarray(evaluate(z), dtype=float)
            if blocks.ndim != 1 or not len(blocks) or not np.isfinite(blocks).all():
                raise ValueError("Expected a finite vector of seed-block scores")
            radius = 1.96 * blocks.std(ddof=1) / np.sqrt(len(blocks)) if len(blocks) > 1 else 1.0
            source = method if len(trials) >= batch and i < len(accepted) else "uniform"
            trials.append(Trial(z.copy(), float(blocks.mean()), float(radius), source))
        current = max(t.score for t in trials)
        if current >= best + gain:
            best, stale = current, 0
        else:
            stale += 1
        if stale >= patience and width < max_dim and len(trials) < budget:
            width *= 2
            flow = Velocity(width, previous=flow)
            stale = 0
    return trials
