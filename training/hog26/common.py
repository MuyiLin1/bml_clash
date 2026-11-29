"""Settings shared by every Hog 2.6 script: the deck, the environment and where the replays are.

Every script must build the environment the same way: the copy ("clone") and the self-play run share
one network, and its shape comes from the environment.
"""
import time
from pathlib import Path

from royalegym import make_env

# Hog 2.6, with RoyaleGym's engine card names (from RoyaleGym's "Cloning a Bot" page).
DECK = ["HogRider", "Musketeer", "Cannon", "IceGolemite", "IceSpirits", "Skeletons", "Fireball", "Log"]

# The IL_Replay files we already downloaded: a folder holding replays/*.parquet.
REPLAYS = Path(__file__).resolve().parents[2] / "ClashAI" / "data" / "hf"

# Everything this folder writes goes here (not in git).
RUNS = Path(__file__).resolve().parent / "runs"


def build_env():
    """Both seats play Hog 2.6 in base forms (the replays are replayed in base forms too).
    Later: heroes=["Musketeer", "IceGolemite"], since most pros play those as heroes."""
    return make_env(deck=DECK)


# --- Fix for a RoyaleLearn 0.5.26 bug ---------------------------------------------------------------
# Self-play's evaluation workers open the snapshot folder once and read its index.json once. Snapshots
# the training process saves later (snap:v2, ...) are then unknown to them, and the first "is the new
# version better?" check fails with KeyError: no snapshot 'snap:v2'. This module is imported by every
# worker (it holds build_env), so patching here reaches them: on an unknown id, read the index again.
def _patch_snapshot_index():
    from royalelearn.ladder import snapshots

    original = snapshots.DiskSnapshotStore._folder

    def _folder(self, snapshot_id):
        if snapshot_id not in self._index:
            for _ in range(3):          # the trainer may be rewriting index.json at this instant
                try:
                    self._read_index()
                    break
                except Exception:
                    time.sleep(0.2)
        return original(self, snapshot_id)

    snapshots.DiskSnapshotStore._folder = _folder


_patch_snapshot_index()
