"""Run from strategy_search with python -m unittest discover -s research/tests -v."""

import unittest

import numpy as np
import torch

from research.actions import FactoredActor
from research.arena import Arena, gate
from research.diagnostics import associate, equilibrium, paired_interval
from research.features import disagreement, mirror
from research.learning import Selector, optimistic_probabilities, update
from research.optimization.flow import Velocity
from research.optimization.search import METHODS, pad, search


class ResearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(12)
        cls.arena = Arena()
        cls.game = cls.arena.play("cycle", 24, False, lambda d: 0.5, capture=True)
        cls.turn = cls.game.turns[-1]
        cls.size = len(cls.turn.decision.inputs)

    def test_factorization_and_reflection(self):
        self.assertEqual(disagreement(0, 2), "timing")
        self.assertEqual(disagreement(1, 577), "card")
        self.assertEqual(disagreement(1, 2), "tile")
        self.assertTrue(all(mirror(mirror(i)) == i for i in range(2305)))
        self.assertEqual(self.turn.mirrored.actor, mirror(self.turn.decision.actor))

    def test_masked_head(self):
        legal = torch.zeros(3, 2305, dtype=torch.bool)
        legal[:, 0] = True
        legal[1, 45] = True
        legal[2, 500:] = True
        logp = FactoredActor(8)(torch.randn(3, 8), legal)
        torch.testing.assert_close(logp.exp().sum(1), torch.ones(3))
        self.assertEqual(logp.exp()[~legal].sum(), 0)

    def test_state_and_deck(self):
        self.assertEqual(self.arena.encoder.ends["strategic"], len(self.turn.decision.state))
        deck = self.arena.decks["giant"]
        np.testing.assert_array_equal(
            self.arena.encoder.deck(deck), self.arena.encoder.deck(deck[::-1])
        )
        self.assertTrue(self.game.boundaries)
        self.assertTrue(all(t % 600 == 0 for t in self.game.boundaries))

    def test_preserve_policy(self):
        net = Selector(self.size)
        for d in [t.decision for t in self.game.turns[:4]]:
            for z in ([0.0, 1.0], [0.3, 0.7], [0.3, 0.7, 0.1, -0.3]):
                self.assertEqual(gate(d, z), gate(d, pad(z, 16)))
                self.assertAlmostEqual(net.policy(z)(d), gate(d, z), places=6)
                self.assertEqual(net.policy(z)(d), net.policy(pad(z, 16))(d))

    def test_lift_transport(self):
        field = Velocity(2)
        field.fit(torch.rand(6, 2), torch.rand(6), epochs=4)
        x = torch.randn(20, 4)
        expanded = Velocity(4, field).transport(x)
        torch.testing.assert_close(expanded[:, :2], field.transport(x[:, :2]))
        torch.testing.assert_close(expanded[:, 2:], x[:, 2:])

    def test_budget_and_plateau(self):
        for method in METHODS:
            calls = []

            def objective(z, calls=calls):
                calls.append(len(z))
                self.assertTrue(np.all(abs(z) <= 1) and min(z[:2]) >= 0)
                return np.array([0.0, 1.0])

            trials = search(objective, method, 1, 9, max_dim=16, batch=2, patience=1)
            self.assertEqual(calls, [2, 2, 2, 2, 4, 4, 8, 8, 16])
            self.assertEqual(len(trials), 9)

    def test_paired_branch(self):
        pair = self.arena.branch(self.game, self.turn, lambda d: 0.5, 1, 88)
        repeat = self.arena.branch(self.game, self.turn, lambda d: 0.5, 1, 88)
        np.testing.assert_array_equal(pair, repeat)

    def test_optimism(self):
        prior = torch.tensor([0.5])
        predictions = torch.tensor([[[0.5, 0.1]], [[0.5, 0.9]]])
        self.assertAlmostEqual(float(optimistic_probabilities(prior, predictions)), 0.5)
        self.assertGreater(float(optimistic_probabilities(prior, predictions, 1.0)), 0.5)

    def test_actor_updates(self):
        critics = [torch.nn.Linear(self.size, 2) for _ in range(3)]
        for natural in [False, True]:
            model = Selector(self.size)
            update(model, [self.game], [0.5, 0.5], critics, natural)
            weights = model.model[-1].weight.detach()
            self.assertTrue(torch.isfinite(weights).all())
            self.assertGreater(float(weights.norm()), 0)

    def test_local_game_and_intervals(self):
        mix, value = equilibrium([[1, -2], [-1, 0]])
        np.testing.assert_allclose(mix, [0.25, 0.75])
        self.assertAlmostEqual(value, -0.5)
        outcomes = np.ones((10, 3, 2))
        self.assertEqual(paired_interval(outcomes, outcomes, 9), [0, 0])
        self.assertIsNone(paired_interval(outcomes[:1], outcomes[:1], 9))

    def test_tracks(self):
        previous = [(2, 1, 4, 10), (2, 1, 5, 10)]
        observed = [(2, 1, 4.9, 10), (2, 1, 4.1, 10), (2, 0, 4, 10)]
        self.assertEqual(associate(previous, observed, 1), [(0, 1), (1, 0)])
        self.assertEqual(associate(previous, observed, 0.01), [])
