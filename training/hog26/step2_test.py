"""Step 2: play a saved bot against every scripted bot in RoyaleGym's ladder and print the results.

usage: python step2_test.py runs/clone_1000 [GAMES]       (default 50 games against each bot)
"""
import sys

from royalegym import CallableOpponent, evaluate, ladder
from royalelearn import Learner

from common import build_env

path = sys.argv[1]
games = int(sys.argv[2]) if len(sys.argv) > 2 else 50
bot = Learner.load_policy(path)                          # bot(obs) -> action
ours = CallableOpponent(lambda obs, mask: bot(obs))      # the shape evaluate() plays: act(obs, mask, rng)
for name, opponent in ladder():
    result = evaluate(ours, opponent, build_env, games=games, names=("our bot", name))
    print(f"--- vs {name} ---", flush=True)
    print(result, flush=True)
