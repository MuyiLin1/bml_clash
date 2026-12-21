"""Step 1c: the starting bots for one network size, copied from pro replays.

usage: python v2_clone.py SIZE pro|field        e.g. python v2_clone.py M pro

  pro    our Hog 2.6 bot: copies 1000 pro Hog 2.6 matches (runs/demos_1000). Self-play starts from it.
  field  the 12-deck opponent: copies 250 pro matches per field deck (runs/field/demos). Fixed in training.
Both reuse the replays already on disk (same game, same observations: only the network is new).
Writes runs/v2/clones/SIZE/pro or .../field. A self-play run needs both at its own size: RoyaleLearn checks
that its opponents and its KL reference have the learner's network shape.
"""
import shutil
import sys

import torch

torch.backends.cuda.matmul.allow_tf32 = False    # exact float32, as in self-play
torch.backends.cudnn.allow_tf32 = False
from royalelearn import Learner
from royaleimitate import clone

from common import build_env
from v2_config import FIELD_DEMOS, PRO_DEMOS, SIZES, TRAIN_THREADS, V2, clone_paths, demo_dir


def main():
    size, which = sys.argv[1], sys.argv[2]
    if size == "XS":
        raise SystemExit("XS uses the bots we already have (runs/clone_1000, runs/field/clone)")
    channels, blocks, critic = SIZES[size]
    out = clone_paths(size)[0 if which == "pro" else 1]
    demos = demo_dir(PRO_DEMOS if which == "pro" else FIELD_DEMOS)
    shutil.rmtree(out, ignore_errors=True)            # written once: a crash leaves a half folder
    out.parent.mkdir(parents=True, exist_ok=True)
    learner = Learner(build_env, save_dir=str(V2 / "unused"), device="cuda", threads=TRAIN_THREADS,
                      trunk_channels=channels, trunk_blocks=blocks, critic_hidden=critic)
    # cache="disk": "auto" may load the packed rows (13-30 GB) into memory, too much for a shared 45 GB machine.
    digest = clone(learner, str(demos), str(out), cache="disk")
    print(f"{size} {which} clone saved: {out} sha256: {digest}", flush=True)


if __name__ == "__main__":
    main()
