"""Regression tests without private checkpoints."""

import unittest
from types import SimpleNamespace

import torch
from royalelearn.api.policy import ObsBatch

from .optimize import step
from .rollout import advantages


class TinyHead(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.zeros(2))

    def forward(self, hidden, obs):
        return self.logits.expand(len(hidden), -1)


class ContinuationTests(unittest.TestCase):
    def test_cut_bootstraps(self):
        reward = torch.tensor([[1.0]])
        value = torch.tensor([[0.5], [4.0]])
        alive = torch.tensor([[False]])
        self.assertEqual(advantages(reward, value, alive, discount=0.5).item(), 2.5)
        self.assertEqual(advantages(reward, value, ~alive, discount=0.5).item(), 0.5)

    def test_no_cross_game_credit(self):
        reward = torch.tensor([[1.0], [100.0]])
        value = torch.zeros(3, 1)
        end = torch.tensor([[True], [False]])
        self.assertEqual(advantages(reward, value, end)[0].item(), 1.0)

    def tiny(self, method, limit=0.01, reverse=False):
        model = SimpleNamespace(actor=SimpleNamespace(head=TinyHead()))
        x = torch.zeros(8, 1)
        obs = ObsBatch(x, x, x, torch.ones(8, 2, dtype=torch.bool))
        old = torch.zeros(8, 2).log_softmax(-1)
        a = torch.ones(8, dtype=torch.long)
        weights = torch.ones(8)
        if reverse:
            weights[(torch.arange(8) % 4) >= 2] = -1
        log = step(
            model, (obs, x, old, a, weights), (obs, x, a), method, 0.05, limit, 8, 12
        )
        return model.actor.head.logits.detach(), log

    def test_holdout_can_veto(self):
        for kwargs in ({"reverse": True}, {"limit": 1.0e-9}):
            logits, log = self.tiny("guided", **kwargs)
            self.assertEqual(log["step_norm"], 0.0)
            torch.testing.assert_close(logits, torch.zeros(2))

    def test_actual_policy_changes_and_budget(self):
        for method in ["ppo", "guided", "random", "flow"]:
            logits, log = self.tiny(method)
            self.assertGreater(logits[1].item(), logits[0].item())
            if method in ("random", "flow"):
                self.assertEqual(len(log["candidates"]), 8)


if __name__ == "__main__":
    unittest.main()
