"""Weighted conditional flow matching on strategy coordinates, independent of Clash."""

import torch
from torch import nn


class Velocity(nn.Module):
    def __init__(self, width, previous=None):
        super().__init__()
        self.width = width
        self.previous = previous
        if previous is not None:
            previous.requires_grad_(False)
        self.residual = nn.Sequential(
            nn.Linear(width + 1, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, width)
        )
        # The new field starts at zero, preserving the old velocity exactly.
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, x, t):
        v = self.residual(torch.cat([x, t], dim=-1))
        if self.previous is None:
            return v
        old = self.previous(x[:, : self.previous.width], t)
        return v + nn.functional.pad(old, (0, self.width - self.previous.width))

    def fit(self, strategies, scores, epochs=60, beta=8):
        """Sample endpoints by score. Regress velocity on straight noisy bridges."""
        # First two coordinates are probabilities, the rest are centered at zero.
        scaled = strategies.clone()
        scaled[:, :2] = 2 * scaled[:, :2] - 1
        endpoints = torch.atanh(scaled.clamp(-0.999, 0.999))
        weights = (scores * beta).softmax(dim=0)
        optimizer = torch.optim.Adam(self.residual.parameters(), lr=0.004)
        for _ in range(epochs):
            end = endpoints[torch.multinomial(weights, 64, replacement=True)]
            end = end + 0.05 * torch.randn_like(end)
            start = torch.randn_like(end)
            t = torch.rand(len(end), 1)
            velocity = self(start.lerp(end, t), t)
            loss = (velocity - (end - start)).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        return float(loss.detach())

    def transport(self, x, steps=12):
        """Midpoint integration keeps gradients for optimization in noise space."""
        t = torch.zeros_like(x[:, :1])
        dt = 1 / steps
        for _ in range(steps):
            middle = x + self(x, t) * (dt / 2)
            x = x + self(middle, t + dt / 2) * dt
            t = t + dt
        return x

    def sample(self, noise):
        bounded = self.transport(noise).tanh()
        return torch.cat([(bounded[:, :2] + 1) / 2, bounded[:, 2:]], dim=1)
