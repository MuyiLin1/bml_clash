"""Step 3: start from the clone and keep improving by playing copies of itself (PPO self-play) on the GPU.

usage: python step3_selfplay.py runs/clone_1000

Checkpoints go to runs/selfplay/. Stop with Ctrl+C once and wait for the "checkpoint" line; running the
same command again carries on from the last checkpoint. Test it with step2_test.py runs/selfplay.
"""
import sys

import msgspec
import torch

# Exact float32 maths on the GPU (TF32 off). With TF32 the GPU rounds the playing pass and the learning
# pass differently, and the gap grew as the bot trained: 0.55% at the start, 2.05% after 31M steps,
# which stopped the run (Nov 24). Exact maths removes the cause instead of loosening the check again.
# Set here, at the top, so RoyaleLearn's worker processes (which re-import this file) get it too.
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
from royaleimitate.artifacts import artifact_digest
from royalelearn import Learner

from common import RUNS, build_env


def main():
    clone_dir = sys.argv[1]
    start = {"path": clone_dir, "sha256": artifact_digest(clone_dir)}   # start from exactly this clone
    learner = Learner(
        build_env,
        save_dir=str(RUNS / "selfplay"),
        opponent="self",          # copies of the learner, past and present, plus the scripted bots
        n_envs=32,                # battles at once
        device="cuda",
        checkpoint_every=200_000,
        extensions={"warm_start": {"init": start}},
    )
    # The "nothing changed since the game was played" check (importance ratio = 1). Exact float32: allow
    # 0.1% (RoyaleLearn's default is 0.01%; batch shapes still differ between the two passes). The faults
    # this check exists for move the ratio by 100% or more, so it still catches them. The tf32 entry is
    # kept only so the settings match the run's earlier checkpoints.
    ppo = learner._settings["ppo"]
    learner._settings["ppo"] = msgspec.structs.replace(
        ppo, ratio_atol={**ppo.ratio_atol, "float32": 1e-3, "tf32": 0.02})
    learner.learn(total_steps=1_000_000_000)


# Required: RoyaleLearn's evaluation workers start by re-importing this file. Without this guard each
# worker would start its own self-play run instead of answering, and the run times out after 180 s.
if __name__ == "__main__":
    main()
