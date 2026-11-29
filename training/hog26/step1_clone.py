"""Step 1: replay Hog 2.6 pro matches in the simulator, then train a network to copy the players.

usage: python step1_clone.py [MATCHES]      (default 1000; try 20 first as a quick check)

Writes runs/demos_<MATCHES>/ (the replayed decisions) and runs/clone_<MATCHES>/ (the trained copy).
If it stops before the "matches written" line, delete both folders and run again.
"""
import sys

from royalelearn import Learner
from royaleimitate import clone, from_replays

from common import DECK, REPLAYS, RUNS, build_env

matches = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
mine = set(DECK)

learner = Learner(build_env, save_dir=str(RUNS / "unused"))   # only lends its network; nothing is trained here
demos = from_replays(learner, str(RUNS / f"demos_{matches}"), matches=matches, data_dir=str(REPLAYS),
                     keep=lambda match: mine in map(set, match.decks))   # matches where a player used Hog 2.6
digest = clone(learner, demos, str(RUNS / f"clone_{matches}"))
print("clone saved:", RUNS / f"clone_{matches}", "sha256:", digest)
