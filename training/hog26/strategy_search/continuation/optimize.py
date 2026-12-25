"""Search actual V3 head changes. No second policy chooses moves at inference."""

import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from research.optimization.flow import Velocity

from .model import distribution, subset


def objective(head, rows, indices):
    """On-policy data only. Evaluate PPO's clipped surrogate and exact categorical KL."""
    obs, x, old, a, adv = rows
    new = distribution(head, x[indices], subset(obs, indices))
    reference = old[indices]
    ratio = (new - reference).gather(1, a[indices, None]).flatten().exp()
    improvement = torch.minimum(
        ratio * adv[indices], ratio.clamp(0.8, 1.2) * adv[indices]
    )
    kl = (reference.exp() * (reference - new)).sum(1)
    return (improvement - adv[indices]).mean(), kl.mean()


def gradient(loss, head):
    grads = torch.autograd.grad(loss, tuple(head.parameters()))
    return torch.cat([g.flatten() for g in grads]).detach()


def direction(g):
    return g / g.norm().clamp_min(1.0e-9)


def step(model, rows, demo, method, radius, limit, budget, seed):
    """Fit two directions on training games. Rank bounded proposals on other games."""
    head = model.actor.head
    base = parameters_to_vector(head.parameters()).detach().clone()
    _, _, _, actions, adv = rows
    # Every block of four rows contains two games with both seats. Hold out
    # the second game at every time, never a different seat of a training game.
    ids = torch.arange(len(actions), device=actions.device)
    train = ids[ids % 4 < 2]
    valid = ids[ids % 4 >= 2]
    gain, _ = objective(head, rows, train)
    pg = gradient(gain, head)
    imitation = torch.zeros_like(pg)
    if method in ("guided", "random", "flow"):
        obs, x, target = demo
        log = distribution(head, x, obs)
        # Separate waits from plays so the common wait label cannot dominate.
        labels = log.gather(1, target[:, None]).flatten()
        groups = [labels[target == 0], labels[target != 0]]
        bc = torch.stack([v.mean() for v in groups if len(v)]).mean()
        imitation = gradient(bc, head)
    aligned = float(direction(pg) @ direction(imitation))
    basis = torch.stack([direction(pg), direction(imitation)]) * radius
    # Include no change and a pure PPO direction even for the combined arm.
    best = base
    best_score = 0.0
    winner = [0.0, 0.0]
    history = []

    @torch.no_grad()
    def trial(coords):
        nonlocal best, best_score, winner
        weights = base + coords.to(base.device) @ basis
        vector_to_parameters(weights, head.parameters())
        held_gain, held_kl = objective(head, rows, valid)
        _, train_kl = objective(head, rows, train)
        drift = max(float(held_kl), float(train_kl))
        score = float(held_gain) - drift
        if not torch.isfinite(held_gain) or not 0 <= drift + 1.0e-6 or drift > limit:
            score = -1.0
        history.append((coords.tolist(), score, drift))
        if score > best_score:
            best_score = score
            best = weights.clone()
            winner = coords.tolist()

    # Reuse one frozen set of observations. This is a surrogate screen, not an
    # independent game evaluation. Every arm has the option to reject all steps.
    try:
        trial(torch.tensor([1.0, 0.0]))
        if method == "guided":
            trial(torch.tensor([1.0, 0.25]))
        elif method in ("random", "flow"):
            rng = torch.Generator().manual_seed(seed)
            field = Velocity(2)
            for i in range(1, budget):
                if method == "flow" and i >= budget // 2:
                    if i == budget // 2:
                        points = torch.tensor([h[0] for h in history])
                        scores = torch.tensor([h[1] for h in history])
                        # Normalize small surrogate differences before fitting.
                        field.fit(
                            points,
                            (scores - scores.mean())
                            / scores.std(unbiased=False).clamp_min(1.0e-6),
                            epochs=32,
                            beta=1.0,
                        )
                    with torch.no_grad():
                        point = field.sample(torch.randn(1, 2, generator=rng))[0]
                else:
                    point = torch.rand(2, generator=rng)
                trial(point)
    finally:
        vector_to_parameters(best, head.parameters())
    return {
        "coefficients": winner,
        "gradient_cosine": aligned,
        "screen_gain": best_score,
        "candidates": history,
        "advantage_std": float(adv.std()),
        "step_norm": float((best - base).norm()),
    }
