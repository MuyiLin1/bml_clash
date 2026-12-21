"""Freeze finished bots: a read-only copy of each that self-play can load as a fixed opponent ("past" tag).

usage: python v3_freeze.py SIZE [NAME ...]      e.g. python v3_freeze.py XS      (all of v2_config's XS bots)

Each source (a saved bot folder, a run folder = its newest checkpoint, or a run's at/<N>M bot) is rebuilt as an
actor artifact in runs/v3/frozen/<NAME>/: weights, the spec RoyaleLearn checks an opponent against, probe rows
proving the weights load into the same function, and the policy/environment records. Then made read-only.
A name already frozen is skipped. Also makes the v2 bot folders it reads read-only.
"""
import os
import stat
import sys
import tempfile
from pathlib import Path

import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
from royaleimitate.artifacts import (ProbeSet, artifact_digest, probe_log_probs, read_actor_artifact,
                                     write_actor_artifact)
from royalelearn import Learner
from royalelearn.extensions import LearningCoordinator, write_environment_record, write_policy_record
from royalelearn.learner import _bot_files
from royalelearn.ladder.snapshots import _decode_tensors

from common import RUNS, build_env
from v2_config import EXTRA_FROZEN, FROZEN, FROZEN_SOURCES, SIZES, TRAIN_THREADS, V2


def read_only(path):
    for root, dirs, files in os.walk(path):
        for name in files:
            p = Path(root) / name
            p.chmod(p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    Path(path).chmod(Path(path).stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def freeze(size, name, source):
    out = FROZEN / name
    if (out / "actor.safetensors").is_file():
        print(f"{name}: already frozen")
        return
    _record, weights = _bot_files(Path(source))
    state = _decode_tensors(weights.read_bytes(), "cpu")
    if state and all(k.startswith("actor.") for k in state):
        state = {k.removeprefix("actor."): v for k, v in state.items()}
    rows = read_actor_artifact(RUNS / "clone_1000").probe.rows     # same observations for every size
    channels, blocks, critic = SIZES[size]
    learner = Learner(build_env, save_dir=str(V2 / "unused"), device="cuda", threads=TRAIN_THREADS,
                      trunk_channels=channels, trunk_blocks=blocks, critic_hidden=critic)
    with tempfile.TemporaryDirectory() as scratch:
        run = LearningCoordinator(learner.config, device=learner.device, resume=None,
                                  run_dir=Path(scratch) / "run", printer=lambda _line: None,
                                  install_signal_handler=False, **learner._kwargs)
        with run:
            actor = run.model.actor
            actor.load_state_dict(state)
            actor.eval()
            log_probs, _mask = probe_log_probs(actor, run.row_codec(), rows)
            FROZEN.mkdir(parents=True, exist_ok=True)
            write_actor_artifact(out, actor.state_dict(), run.snapshot_template,
                                 probe=ProbeSet(rows=rows, log_probs=log_probs))
            write_policy_record(out, run.spec, learner.config.net)
            write_environment_record(out, learner.environment)
    read_only(out)
    if Path(source).is_dir() and "at" in Path(source).parts:
        read_only(source)
    print(f"{name}: frozen from {source} -> {out} (sha256 {artifact_digest(out)[:12]})", flush=True)


def main():
    size = sys.argv[1]
    wanted = set(sys.argv[2:])
    for name, source in FROZEN_SOURCES.get(size, []) + EXTRA_FROZEN.get(size, []):
        if (not wanted or name in wanted) and Path(source).exists():
            freeze(size, name, source)


if __name__ == "__main__":
    main()
