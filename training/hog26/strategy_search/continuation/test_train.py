"""Run the actual simulator and export path with disposable random weights."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from royalelearn import config
from royalelearn.testing import read_env_spec

from .compare import compare
from .evaluate import play
from .model import HOG, V3, digest
from .pca import probe
from .train import main, save, student


class PipelineTest(unittest.TestCase):
    def test_training(self):
        torch.set_num_threads(1)
        spec = read_env_spec(config.default_env_spec())
        net = config.NetConfig(
            channels=32,
            blocks=2,
            card_embed=32,
            separate_trunks=False,
            autocast_dtype="float32",
        )
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "environment.json").write_text("{}")
            base = root / "base"
            save(student(spec, net, "cpu", 0), spec, net, root, base)
            sha = digest(base / "actor.safetensors")
            report = probe(V3(base, base, "cpu"), 2, 24, 42)
            self.assertGreater(report[-1]["choices"], 0)
            self.assertAlmostEqual(report[-1]["retained"], 1.0)
            self.assertLess(abs(report[-1]["mean_kl"]), 1e-5)
            for mode in ("direct", "small"):
                out = root / mode
                argv = [
                    "train",
                    "--actor",
                    str(base),
                    "--pair",
                    str(base),
                    "--out",
                    str(out),
                    "--device",
                    "cpu",
                    "--games",
                    "2",
                    "--horizon",
                    "24",
                    "--batch",
                    "16",
                    "--updates",
                    "1",
                ]
                if mode == "small":
                    argv += ["--distill", "1", "--channels", "16", "--blocks", "1"]
                with patch("sys.argv", argv):
                    main()
                last = out / "ppo-1"
                model = V3(last, last, "cpu")
                self.assertEqual(model.config.channels, 16 if mode == "small" else 32)
                before = out / "distill-1" if mode == "small" else base
                for name in ("actor.safetensors", "critic.safetensors"):
                    self.assertNotEqual(digest(before / name), digest(last / name))
            self.assertEqual(sha, digest(base / "actor.safetensors"))
            games = play(
                model.actor,
                V3(base, base, "cpu").actor,
                [{"deck": HOG, "archetype": "Hog"}],
                602,
                "cpu",
            )
            self.assertEqual({g["blue"] for g in games}, {True, False})

    def test_paired(self):
        import json

        def row(actor, score, seed=7):
            return json.dumps(
                {
                    "actor": actor,
                    "games": [
                        {"deck": "test", "blue": True, "seed": seed, "score": score}
                    ],
                }
            )

        self.assertEqual(
            list(compare([row("a", 0.5), row("b", 1)]))[1]["delta_points"], 50
        )
        with self.assertRaises(ValueError):
            list(compare([row("a", 0), row("b", 1, 8)]))
