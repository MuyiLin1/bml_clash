"""Step 1b: the "ruler", a fixed test opponent that plays the 12 field decks and that no run trains against.

usage: python v2_ruler.py

Same recipe as field2_clone.py (today's network size, 250 pro matches per field deck), but on a DIFFERENT set of
matches: the 250 per deck field2_clone.py used are skipped and the next 250 are taken. Every bot is scored
against this one opponent, so scores are comparable across sizes and runs, and no run gets a better score just
for having trained against the exact bot it is tested on. Writes runs/v2/ruler_demos/ and runs/v2/ruler/.
"""
import shutil
from collections import Counter

from royalelearn import Learner
from royaleimitate import clone, from_replays

from common import REPLAYS, build_env
from v2_config import RULER, RULER_PER_DECK, V2, field_decks, field_names

PER_DECK = RULER_PER_DECK
FIELD2_PER_DECK = 250          # what field2_clone.py took per deck: always skipped
decks = {frozenset(deck): name for deck, name in zip(field_decks(), field_names())}
used, taken = Counter(), Counter()


def keep(match):
    # Replays field2_clone.py's own choice first (same dataset order, same rule), so its matches are skipped.
    for deck in match.decks:
        name = decks.get(frozenset(deck))
        if name is not None and used[name] < FIELD2_PER_DECK:
            used[name] += 1
            return False
    for deck in match.decks:
        name = decks.get(frozenset(deck))
        if name is not None and taken[name] < PER_DECK:
            taken[name] += 1
            return True
    return False


def main():
    for folder in (V2 / "ruler_demos", RULER):      # a crash leaves half-written folders; start clean
        shutil.rmtree(folder, ignore_errors=True)
    learner = Learner(build_env, save_dir=str(V2 / "unused"))   # only lends its network (today's size)
    demos = from_replays(learner, str(V2 / "ruler_demos"), matches=PER_DECK * len(decks),
                         data_dir=str(REPLAYS), keep=keep)
    print("matches kept per deck:", dict(taken), flush=True)
    digest = clone(learner, demos, str(RULER), cache="disk")
    print("ruler saved:", RULER, "sha256:", digest, flush=True)


if __name__ == "__main__":
    main()
