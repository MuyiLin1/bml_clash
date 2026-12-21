"""Run with python -m unittest discover -s tests -v from strategy_search/."""

import unittest
from types import SimpleNamespace

import numpy as np

from flow_search.demo import Demo
from flow_search.experiment import Settings, run
from flow_search.policy import choose_action
from flow_search.proposals import Mixture, Observation, propose
from flow_search.simulator import Simulator


class SearchTests(unittest.TestCase):
    def test_disagreement_types(self):
        rng = np.random.default_rng(5)
        for actor, clone in [(0, 7), (7, 0), (4, 7), (4, 4)]:
            self.assertEqual(choose_action(actor, clone, [0, 0], rng), actor)
            self.assertEqual(choose_action(actor, clone, [1, 1], rng), clone)
        self.assertEqual(choose_action(0, 7, [1, 0], rng), 7)
        self.assertEqual(choose_action(4, 7, [1, 0], rng), 4)

    def test_shared_probability(self):
        batch = propose("shared", np.random.default_rng(4), [], 20)
        np.testing.assert_array_equal(batch[:, 0], batch[:, 1])

    def test_one_component_has_known_transport(self):
        mixture = Mixture(np.array([[1.5, -1.0]]), np.zeros(1))
        noise = np.random.default_rng(1).normal(size=(20, 2))
        expected = mixture.centers + mixture.spread * noise
        np.testing.assert_allclose(mixture.transport(noise), expected, atol=1e-12)

    def test_two_component_distribution(self):
        history = [Observation(np.array([0.2, 0.8]), 0.7),
                   Observation(np.array([0.8, 0.25]), 0.65)]
        rng = np.random.default_rng(9)
        flow = propose("flow", rng, history, 10000)
        direct = propose("direct", rng, history, 10000)
        np.testing.assert_allclose(flow.mean(0), direct.mean(0), atol=0.02)
        np.testing.assert_allclose(np.cov(flow.T), np.cov(direct.T), atol=0.01)

    def test_default_demo(self):
        records = list(run(Demo(), Settings()))
        self.assertEqual(len(records), 4 * 4 * 8 + 5)
        self.assertEqual(records[-5]["delta"], 0)
        self.assertEqual(records[-1]["score"], 74 / 96)
        self.assertTrue(all(row["mode"] == "synthetic" for row in records))

    def test_separate_panels(self):
        calls = []

        class Recorder(Demo):
            def evaluate(self, strategy, seed, final):
                calls.append((seed, final))
                return np.array([1.0, 0.0])

        list(run(Recorder(), Settings(rounds=2, batch=1)))
        self.assertEqual(calls, [(100000, False)] * 8 + [(900000, True)] * 5)

    def test_side_scoring_and_truncation(self):
        # No RoyaleGym installation needed. Stand in for a finished battle.
        engine = Simulator.__new__(Simulator)
        engine.actor = SimpleNamespace()
        engine.clone = SimpleNamespace()
        state = SimpleNamespace(game_over=True, winner=0)
        env = SimpleNamespace(agents=[], reset=lambda seed: ({}, {}), battle_state=state)
        args = (env, SimpleNamespace(), [0, 0], 0, 42)
        self.assertEqual(engine.play_game(*args, blue=True), 1)
        self.assertEqual(engine.play_game(*args, blue=False), 0)
        state.winner = -1
        self.assertEqual(engine.play_game(*args, blue=True), 0.5)
        state.game_over = False
        with self.assertRaises(RuntimeError):
            engine.play_game(*args, blue=True)
