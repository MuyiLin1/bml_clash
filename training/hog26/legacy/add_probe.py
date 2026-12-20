"""Add the probe rows a warm start needs to a bot folder copied from a self-play snapshot.

usage: python add_probe.py BOT_FOLDER [PROBE_SOURCE]      e.g. python add_probe.py runs/hog_v1

A warm start refuses a folder without probe.safetensors: it replays those observations through the loaded
network and checks the move odds match the ones recorded, to prove the weights loaded correctly. Snapshot
folders have no probe, so this takes the observations from PROBE_SOURCE (default runs/clone_1000), records
BOT_FOLDER's own odds on them, and writes BOT_FOLDER/probe.safetensors. Prints the folder's new sha256.
"""
import sys
import tempfile
from pathlib import Path

import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
from royaleimitate.artifacts import (PROBE_NAME, ProbeSet, artifact_digest, load_actor_state,
                                     probe_log_probs, read_actor_artifact)
from royalelearn import Learner
from royalelearn.extensions import LearningCoordinator

from common import RUNS, build_env


def main():
    folder = Path(sys.argv[1])
    source = Path(sys.argv[2]) if len(sys.argv) > 2 else RUNS / "clone_1000"
    if (folder / PROBE_NAME).exists():
        sys.exit(f"{folder} already has {PROBE_NAME}")
    rows = read_actor_artifact(source).probe.rows
    learner = Learner(build_env, save_dir=str(RUNS / "unused"), device="cuda")
    with tempfile.TemporaryDirectory() as scratch:
        run = LearningCoordinator(learner.config, device=learner.device, resume=None,
                                  run_dir=Path(scratch) / "run", printer=lambda _line: None,
                                  install_signal_handler=False, **learner._kwargs)
        with run:
            actor = run.model.actor
            load_actor_state(actor, read_actor_artifact(folder), what=str(folder))
            actor.eval()
            log_probs, _mask = probe_log_probs(actor, run.row_codec(), rows)
    from safetensors.torch import save

    (folder / PROBE_NAME).write_bytes(save({"rows": torch.from_numpy(rows),
                                            "log_probs": torch.from_numpy(log_probs)}))
    probe = read_actor_artifact(folder).probe
    assert isinstance(probe, ProbeSet) and probe.rows.shape == rows.shape
    print(f"wrote {folder / PROBE_NAME}: {rows.shape[0]} rows; sha256 {artifact_digest(folder)}")


if __name__ == "__main__":
    main()
