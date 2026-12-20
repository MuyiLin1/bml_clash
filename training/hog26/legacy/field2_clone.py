"""Field step 2: one opponent bot ("field clone") that copies pros playing the 12 field decks.

usage: python field2_clone.py [MATCHES_PER_DECK]      (default 250, so 3000 matches in all)

Reads runs/field/decks.json (field1_decks.py), replays pro matches in which a player used one of the 12
decks, and trains one network to copy both players. It sees its own hand, so the same bot can play any
of the 12 decks in self-play. Writes runs/field/demos/ and runs/field/clone/ (the bot).
"""
import json
import sys
from collections import Counter

from royalelearn import Learner
from royaleimitate import clone, from_replays

from common import REPLAYS, RUNS, build_env

per_deck = int(sys.argv[1]) if len(sys.argv) > 1 else 250
field = json.loads((RUNS / "field" / "decks.json").read_text())["field"]
decks = {frozenset(entry["deck"]): entry["archetype"] for entry in field}
taken = Counter()


def keep(match):
    """A match with a field deck whose quota is not full yet (counted when kept, so a match that then
    fails to replay still uses up its place: the totals can come out a little under the quota)."""
    for deck in match.decks:
        name = decks.get(frozenset(deck))
        if name is not None and taken[name] < per_deck:
            taken[name] += 1
            return True
    return False


def main():
    learner = Learner(build_env, save_dir=str(RUNS / "unused"))   # only lends its network
    demos = from_replays(learner, str(RUNS / "field" / "demos"), matches=per_deck * len(decks),
                         data_dir=str(REPLAYS), keep=keep)
    print("matches kept per deck:", dict(taken), flush=True)
    digest = clone(learner, demos, str(RUNS / "field" / "clone"))
    print("field clone saved:", RUNS / "field" / "clone", "sha256:", digest, flush=True)


if __name__ == "__main__":
    main()
