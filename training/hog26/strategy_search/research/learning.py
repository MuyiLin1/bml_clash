"""Learn state values and a small strategy-conditioned actor over two legal proposals."""

from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def tensor(rows):
    return torch.as_tensor(np.asarray(rows), dtype=torch.float32)


def network(size, outputs=1):
    return nn.Sequential(nn.Linear(size, 32), nn.Tanh(), nn.Linear(32, outputs))


def fit_value(x, y, epochs=40, outputs=1):
    """Binary cross-entropy also accepts soft targets from a later segment."""
    model = network(x.shape[1], outputs)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.008)
    for _ in range(epochs):
        loss = F.binary_cross_entropy_with_logits(model(x), y.reshape(-1, outputs))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


def feature_study(train, validation, ends):
    """Fit nested feature sets. Average losses by game so long matches don't dominate."""

    def flatten(games):
        states, targets = [], []
        for game in games:
            for turn in game.turns:
                states.append(turn.decision.state)
                targets.append(game.outcome)
        return tensor(states), tensor(targets)

    x, y = flatten(train)
    report = {}
    for name, end in ends.items():
        model = fit_value(x[:, :end], y)
        losses = []
        for game in validation:
            if game.turns:
                vx, vy = flatten([game])
                with torch.no_grad():
                    losses.append(
                        float(F.binary_cross_entropy_with_logits(model(vx[:, :end]).flatten(), vy))
                    )
        report[name] = {"width": end, "held_out_bce": float(np.mean(losses))}
    return report


def learn_critics(samples, members=4):
    """Each member sees a bootstrap of whole source games and their paired Q targets."""
    games = sorted({row[0] for row in samples})
    ensemble = []
    for _ in range(members):
        ids = torch.randint(len(games), (len(games),)).tolist()
        rows = [row for i in ids for row in samples if row[0] == games[i]]
        x = tensor([turn.decision.inputs for _, turn, _ in rows])
        y = tensor([pair.mean(axis=0) for _, _, pair in rows])
        ensemble.append(fit_value(x, y, outputs=2))
    return ensemble


def optimistic_probabilities(prior, predictions, exploration=0.0, beta=3.0):
    """Two choices per state. Drop the uncertainty bonus during evaluation."""
    quality = predictions.mean(0) + exploration * predictions.std(0, unbiased=False)
    weights = torch.stack([1 - prior, prior], 1)
    return (weights.clamp_min(1.0e-6).log() + beta * quality).softmax(1)[:, 1]


class Selector(nn.Module):
    """A residual on top of the old two-probability gate. Zero weights recover it."""

    def __init__(self, size):
        super().__init__()
        self.model = network(size)
        nn.init.zeros_(self.model[-1].weight)
        nn.init.zeros_(self.model[-1].bias)

    def forward(self, inputs, timing, controls, z):
        base = torch.where(timing, z[0], z[1])
        shift = (controls[:, : len(z) - 2] * z[2:]).sum(1) * 0.25
        residual = self.model(inputs).flatten().sigmoid() - 0.5
        return (base + shift + residual).clamp(0, 1)

    def policy(self, z, ensemble=(), exploration=0.0):
        strategy = tensor(z)

        @torch.no_grad()
        def choose(d):
            x = tensor([d.inputs])
            prior = self(x, torch.tensor([d.kind == "timing"]), tensor([d.controls]), strategy)
            if ensemble:
                estimates = torch.stack([member(x).sigmoid() for member in ensemble])
                prior = optimistic_probabilities(prior, estimates, exploration)
            return float(prior.item())

        return choose


def uncertainty(critics, inputs):
    with torch.no_grad():
        q = torch.stack([net(inputs).sigmoid() for net in critics])
        return q.mean(0), q.std(0, unbiased=False).mean(1)


def replay_fit(actor, samples, epochs=25, augment=False):
    """Imitate the better branch. Decisive paired outcomes receive more weight."""
    rows = []
    for _, turn, scores in samples:
        delta = (scores[:, 1] - scores[:, 0]).mean()
        for d in [turn.decision, turn.mirrored] if augment else [turn.decision]:
            rows.append((d, delta))
    x = tensor([d.inputs for d, _ in rows])
    delta = tensor([v for _, v in rows])
    # A tie supplies no preference. Signed labels avoid copying a costly clone error.
    weights = delta.abs() * (1 + delta.abs())
    optimizer = torch.optim.Adam(actor.parameters(), lr=0.003)
    for _ in range(epochs):
        logits = actor.model(x).flatten()
        loss = F.binary_cross_entropy_with_logits(logits, (delta > 0).float(), reduction="none")
        optimizer.zero_grad()
        (weights * loss).mean().backward()
        optimizer.step()


def update(actor, games, z, critics, natural=False, baseline=None, epochs=3, exploration=0.0):
    """Clipped policy update on sampled disagreements with a state-dependent KL cost.

    Pseudocode: keep rollout probabilities fixed, estimate advantages, penalize
    drift from the frozen selector less where alternatives disagree in value.
    """
    rows = [(turn, game.outcome) for game in games for turn in game.turns]
    if not rows:
        return
    turns, returns = zip(*rows)
    x = tensor([t.decision.inputs for t in turns])
    controls = tensor([t.decision.controls for t in turns])
    timing = torch.tensor([t.decision.kind == "timing" for t in turns])
    chosen = tensor([t.chosen for t in turns])
    old = tensor([t.probability for t in turns]).clamp(1.0e-5, 1 - 1.0e-5)
    q, spread = uncertainty(critics, x)
    expected = (1 - old) * q[:, 0] + old * q[:, 1]
    advantage = tensor(returns) - expected
    # The anchor is a smoothed preference for the reference bot in a disagreement.
    anchor = 0.9 if baseline is None else baseline
    penalty = 0.05 / (1 + 5 * spread + 3 * (q[:, 0] - q[:, 1]).abs())
    optimizer = torch.optim.Adam(actor.parameters(), lr=0.002)
    for _ in range(1 if natural else epochs):
        p = actor(x, timing, controls, tensor(z)).clamp(1.0e-5, 1 - 1.0e-5)
        if exploration:
            with torch.no_grad():
                predictions = torch.stack([net(x).sigmoid() for net in critics])
            p = optimistic_probabilities(p, predictions, exploration).clamp(1.0e-5, 1 - 1.0e-5)
        ratio = torch.where(chosen.bool(), p / old, (1 - p) / (1 - old))
        clipped = torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)
        kl = p * (p / anchor).log() + (1 - p) * ((1 - p) / (1 - anchor)).log()
        loss = (penalty * kl - clipped).mean()
        if natural:
            natural_step(actor, loss, p)
        else:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


def natural_step(actor, loss, probabilities):
    """Damped Bernoulli Fisher solve with conjugate gradients and a KL-sized step."""
    params = tuple(actor.parameters())

    def grad(value, graph=False):
        return torch.cat(
            [
                g.flatten()
                for g in torch.autograd.grad(value, params, create_graph=graph, retain_graph=True)
            ]
        )

    p = probabilities
    ref = p.detach()
    kl = (ref * (ref / p).log() + (1 - ref) * ((1 - ref) / (1 - p)).log()).mean()
    first = grad(kl, True)
    gradient = grad(loss)
    residual = direction = gradient
    step = torch.zeros_like(gradient)
    for _ in range(8):
        if residual.norm() < 1.0e-7:
            break
        product = grad(first @ direction) + 0.1 * direction
        alpha = (residual @ residual) / (direction @ product).clamp_min(1.0e-12)
        step = step + alpha * direction
        new = residual - alpha * product
        direction = new + ((new @ new) / (residual @ residual)) * direction
        residual = new
    scale = (0.01 / (gradient @ step).clamp_min(1.0e-8)).sqrt().clamp_max(1.0)
    weights = nn.utils.parameters_to_vector(params).detach()
    nn.utils.vector_to_parameters(weights - scale * step, params)


def landscape(before, after, validation):
    """Interpolate compatible weights and record held-out outcome-weighted preference loss."""
    net = deepcopy(before)
    turns = [t for game in validation for t in game.turns]
    x = tensor([t.decision.inputs for t in turns])
    # Validation plays came from a fair selector. Score the winning choice, or
    # the unchosen alternative on a loss, as a noisy preference diagnostic.
    labels = tensor(
        [
            t.chosen if game.outcome == 1 else 1 - t.chosen if game.outcome == 0 else 0.5
            for game in validation
            for t in game.turns
        ]
    )
    losses = []
    with torch.no_grad():
        for fraction in np.linspace(0, 1, 11):
            for param, a, b in zip(net.parameters(), before.parameters(), after.parameters()):
                param.copy_(a.lerp(b, float(fraction)))
            p = net(
                x,
                torch.tensor([t.decision.kind == "timing" for t in turns]),
                tensor([t.decision.controls for t in turns]),
                tensor([0.5, 0.5]),
            )
            losses.append(float(F.binary_cross_entropy(p, labels)))
    return losses
