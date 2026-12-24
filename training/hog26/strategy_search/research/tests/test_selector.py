"""The training comparison must isolate the selector and use identical panels."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from research.__main__ import compare
from research.learning import Selector


class SelectorComparison(unittest.TestCase):
    def test_three_arms(self):
        panels = []
        observed = SimpleNamespace(inputs=np.zeros(3), controls=np.zeros(14), kind="timing")

        def evaluate(chooser, pairs, seed, final):
            panels.append((pairs, seed, final))
            return np.full((pairs, 1, 2), chooser(observed))

        arena = SimpleNamespace(
            encoder=SimpleNamespace(names=["abc"]), decks=["cycle"], panel=evaluate
        )
        net = Selector(3)
        with torch.no_grad():
            net.model[-1].bias.fill_(1.0)
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder) / "demo.pt"
            torch.save(
                {
                    "actors": ["push", "patient"],
                    "width": 3,
                    "cards": ["abc"],
                    "selector": net.state_dict(),
                },
                model,
            )
            args = SimpleNamespace(
                actor="push",
                clone="patient",
                selector_only=True,
                methods=[],
                model=model,
                seed=42,
                test_pairs=2,
            )
            result = compare(args, arena)
        self.assertEqual(result["search"], {})
        self.assertEqual(panels, [(2, 2000042, True)] * 3)
        self.assertEqual(result["test"]["actor"]["score"], 0.0)
        self.assertEqual(result["test"]["untrained"]["score"], 0.5)
        self.assertAlmostEqual(result["test"]["trained"]["score"], 0.7310586, places=6)
