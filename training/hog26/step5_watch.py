"""Step 5: record ONE game between two players and save it as a web page you can watch.

usage: python step5_watch.py BLUE RED [SEED]
  BLUE / RED: a saved bot folder (runs/clone_1000, runs/selfplay = its newest checkpoint)
              or a scripted bot name: noop, random, first-affordable, defend, push, patient
examples:
  python step5_watch.py runs/selfplay runs/clone_1000
  python step5_watch.py runs/selfplay patient 3

Writes runs/watch/<blue>_vs_<red>_seed<SEED>.html: one self-contained page (RoyaleGym's own replay
viewer) showing the board, units, HP bars, elixir, hands and every card played. Copy it to your
laptop and double-click it.
"""
import sys
from pathlib import Path

from royalegym import CallableOpponent, ReplayRecorder, ladder, make_env, save_trace
from royalegym.evaluate import play_one
from royalegym.render import write_html
from royalelearn import Learner

from common import DECK, RUNS


def player(spec):
    scripted = dict(ladder())
    if spec in scripted:
        return scripted[spec]
    bot = Learner.load_policy(spec)
    return CallableOpponent(lambda obs, mask: bot(obs))


def short(spec):
    return Path(spec).name


def main():
    blue, red = sys.argv[1], sys.argv[2]
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    recorder = ReplayRecorder(frame_every_tick=True)
    env = make_env(deck=DECK, recorder=recorder)        # same game as training, plus a recorder
    winner, ticks, margin = play_one(env, player(blue), player(red), seed)
    out = RUNS / "watch"
    out.mkdir(parents=True, exist_ok=True)
    name = f"{short(blue)}_vs_{short(red)}_seed{seed}"
    save_trace(recorder.trace, out / f"{name}.msgpack")
    page = write_html(recorder.trace, out / f"{name}.html", title=f"{blue} (blue) vs {red} (red)", stride=2)
    print(f"winner: {winner}   crowns blue minus red: {margin}   length: {ticks} ticks ({ticks / 20:.0f} s)")
    print(f"page: {page}")


if __name__ == "__main__":
    main()
