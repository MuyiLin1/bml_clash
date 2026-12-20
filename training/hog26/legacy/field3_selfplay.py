"""Field step 3: self-play against the 12 field decks, kept close to how pros play (KL penalty).

usage: python field3_selfplay.py NAME KL_BUDGET [TOTAL_STEPS]
       e.g. python field3_selfplay.py kl_med 0.5 20000000

Starts from runs/hog_v1 (our best Hog 2.6 bot, frozen) and writes runs/field_<NAME>/. Our seat always plays
Hog 2.6. Who it meets (share of battles):
  20% itself (Hog 2.6 mirror)
  65% the pool: the field clone (runs/field/clone) and the pro Hog clone (runs/clone_1000), both frozen, plus
      past versions of itself as the run saves them. Here the opponent plays one of the 12 field decks.
  15% scripted bots (defend, push, patient), also with a field deck.
KL penalty: a cost for moving away from the pro Hog clone (runs/clone_1000). KL_BUDGET is how far (in nats per
decision) the bot may drift: the penalty's strength adjusts itself to hold the drift near that number.
Lower = closer to pro play. Running the same command again carries on from the last checkpoint.
"""
import hashlib
import json
import sys

import msgspec
import torch

# Exact float32 on the GPU (see step3_selfplay.py: TF32 rounding stopped the last run). At the top so the
# worker processes, which re-import this file, get it too.
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
from royaleimitate.artifacts import artifact_digest
from royalelearn import Learner
from royalelearn import config as cfg

from common import DECK, RUNS, build_env

START = RUNS / "hog_v1"
PRO = RUNS / "clone_1000"
FIELD = RUNS / "field" / "clone"


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    name, budget = sys.argv[1], float(sys.argv[2])
    total = int(sys.argv[3]) if len(sys.argv) > 3 else 20_000_000
    field_decks = [entry["deck"] for entry in json.loads((RUNS / "field" / "decks.json").read_text())["field"]]
    imitation = {
        "references": {"pro": {"kind": "snapshot", "path": str(PRO), "sha256": artifact_digest(PRO),
                               "self_test_atol": 1e-4}},
        "regularisers": [{"kind": "reference_kl", "name": "pro", "reference": "pro",
                          "budget": {"kind": "constant", "value": budget}}],
    }
    learner = Learner(
        build_env,
        save_dir=str(RUNS / f"field_{name}"),
        opponent="self",
        n_envs=32,
        device="cuda",
        checkpoint_every=500_000,
        extensions={"warm_start": {"init": {"path": str(START), "sha256": artifact_digest(START),
                                            "self_test_atol": 1e-4}},
                    "imitation": imitation},
    )
    seeds = (
        cfg.SeedSnapshot(name="field", path=str(FIELD), sha256=file_sha(FIELD / "actor.safetensors"), weight=4.0),
        cfg.SeedSnapshot(name="pro_hog", path=str(PRO), sha256=file_sha(PRO / "actor.safetensors")),
    )
    learner._settings["ladder"] = msgspec.structs.replace(
        learner._settings["ladder"],
        mix=(0.20, 0.65, 0.15),
        seed_snapshots=seeds,
        seat_decks=cfg.SeatDecks(deck=tuple(DECK), field=tuple(tuple(deck) for deck in field_decks)),
        scripted_opponents=("scripted:defend", "scripted:push", "scripted:patient"),
    )
    # Same "nothing changed since the game was played" tolerance as step3_selfplay.py.
    ppo = learner._settings["ppo"]
    learner._settings["ppo"] = msgspec.structs.replace(
        ppo, ratio_atol={**ppo.ratio_atol, "float32": 1e-3, "tf32": 0.02})
    learner.learn(total_steps=total)


# Required: RoyaleLearn's worker processes re-import this file.
if __name__ == "__main__":
    main()
