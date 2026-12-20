"""Step 4: play two saved bots against each other, e.g. the self-play bot against the clone it started from.

usage: python step4_compare.py runs/selfplay runs/clone_1000 [GAMES]     (default 100 games)

A run folder (runs/selfplay) loads its newest checkpoint. Half the games are played with each bot on
each side, with the same battle seeds, so neither bot gets the easier seat.
"""
import sys

from royalegym import CallableOpponent, evaluate
from royalelearn import Learner

from common import build_env


def as_player(path):
    bot = Learner.load_policy(path)
    return CallableOpponent(lambda obs, mask: bot(obs))


def main():
    a, b = sys.argv[1], sys.argv[2]
    games = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    result = evaluate(as_player(a), as_player(b), build_env, games=games, names=(a, b))
    print(f"--- {a} vs {b} ---", flush=True)
    print(result, flush=True)


if __name__ == "__main__":
    main()
