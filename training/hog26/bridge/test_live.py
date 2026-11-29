"""Closed-loop test of live_play.Player, with the simulator standing in for the phone.

Each game is played twice with the same bot and seed:
  DIRECT : the bot gets the simulator's own input and its move goes straight into the game.
  LIVE   : a perfect screen reader (test_bridge.perfect_cv) -> live_play.Player -> (slot, tile) tap ->
           the tap is turned back into a game move exactly as the game would read it.
If the bridge and the tap maths are right, both games are identical move for move.

usage: python test_live.py [GAMES] [--bot FOLDER_OR_SCRIPTED_NAME]     (default bot: first-affordable)
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_bridge as T  # noqa: E402
from live_play import ROWS, Player, build_env, load_policy  # noqa: E402
from royalegym import ladder  # noqa: E402


def play(seed: int, bot: str, live: bool) -> tuple[list, tuple]:
    env = build_env()
    obs, _ = env.reset(seed=seed)
    T._SPELL_IDS.clear()
    policy = load_policy(bot, seed=seed)
    player = Player(policy, cooldown=0) if live else None
    red, rng = dict(ladder())["push"], np.random.default_rng(1000 + seed)
    moves = []
    while env.agents:
        s = env.battle_state
        if live:
            tap, _ = player.decide(T.perfect_cv(player.bridge, s, random.Random(0)))
            if tap is None:
                a = env.action_parser.noop()
            else:
                slot, (col, row) = tap                      # what the phone would receive
                a = env.action_parser.encode(slot, col, ROWS - 1 - row)
        else:
            a = policy(obs["blue"])
        if a != env.action_parser.noop():
            moves.append((s.tick, int(a)))
        obs, *_ = env.step({"blue": int(a), "red": int(red.act(obs["red"], obs["red"]["action_mask"], rng))})
    s = env.battle_state
    return moves, tuple(tuple(p.tower_hp) for p in s.players)


if __name__ == "__main__":
    games = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 3
    bot = sys.argv[sys.argv.index("--bot") + 1] if "--bot" in sys.argv else "first-affordable"
    same = 0
    for g in range(games):
        d_moves, d_end = play(g, bot, live=False)
        l_moves, l_end = play(g, bot, live=True)
        first = next((i for i, (x, y) in enumerate(zip(d_moves, l_moves)) if x != y), None)
        ok = d_moves == l_moves and d_end == l_end
        same += ok
        print(f"game {g}: direct {len(d_moves)} moves, live {len(l_moves)} moves -> "
              f"{'IDENTICAL' if ok else f'differ from move {first}'}; final towers {'same' if d_end == l_end else 'differ'}")
    print(f"{same}/{games} games identical")
