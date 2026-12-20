"""Step 3: lookahead. Does "thinking a few seconds ahead" in the simulator make a bot win more?

usage: python v2_lookahead.py BOT LABEL [--procs N] [--games G] [--horizon H --top-k K --rollouts R]
       e.g. python v2_lookahead.py runs/hog_v1 hog_v1 --procs 12

At each of its decisions the bot:
  1. samples its own move SAMPLES times and keeps the TOP_K most frequent distinct moves (its favourites);
     if every sample is "wait" it just waits (most decisions), which keeps this affordable;
  2. for each favourite, copies the game exactly (RoyaleSim save/load, checked on the cluster: same state,
     same future), plays that move and then ROLLOUTS short futures of HORIZON decisions (~0.5 s each) with
     both bots playing normally;
  3. plays the favourite whose futures went best: (our tower health - theirs, as fractions) + 3 per crown
     ahead, +-10 for a won/lost game.
The same bot also plays WITHOUT lookahead on the same seeds, so the two scores compare directly.
Opponent: the ruler on the 12 field decks. Note: the copied game includes the opponent's hidden hand, so the
rollouts "peek" at it. Fine for measuring what search can add; a real-game version would have to guess it.
Writes runs/v2/evals/lookahead_<LABEL>.json.
"""
import argparse
import json
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np

from common import DECK
from v2_config import EVAL_DIR, GAMES_LOOKAHEAD, RULER, field_decks, field_names

SAMPLES, TOP_K, ROLLOUTS, HORIZON = 16, 4, 2, 8
WAIT = 0


def load(path, seed):
    from royalelearn import Learner
    from royalelearn.learner import Bot

    bot = Learner.load_policy(path)
    bot._rng = np.random.default_rng(seed)     # its own sampling stream, so rollouts never disturb the game's
    assert isinstance(bot, Bot)
    return bot


def standing(state, team):
    """How well `team` stands: tower health fractions and crowns, both sides."""
    def health(p):
        return sum(hp / max(1, top) for hp, top in zip(p.tower_hp, p.tower_max_hp))
    me, them = state.players[team], state.players[1 - team]
    value = health(me) - health(them) + 3.0 * (me.crowns - them.crowns)
    if state.game_over:
        value += 0.0 if state.winner not in (0, 1) else (10.0 if state.winner == team else -10.0)
    return value


def choose(env, scratch, obs, me, them, bot, sim_me, sim_them):
    """The bot's move at this decision, with lookahead."""
    votes = Counter(bot(obs[me]) for _ in range(SAMPLES))
    favourites = [a for a, _ in votes.most_common(TOP_K)]
    if favourites == [WAIT]:
        return WAIT
    team = 0 if me == "blue" else 1
    snapshot = env.snapshot()
    best, best_value = favourites[0], -np.inf
    for action in favourites:
        value = 0.0
        for _ in range(ROLLOUTS):
            o, _info = scratch.reset(options={"snapshot": snapshot})
            moves = {me: action, them: sim_them(o[them])}
            for step in range(HORIZON):
                o, _r, term, trunc, _i = scratch.step(moves)
                if not scratch.agents or any(term.values()) or any(trunc.values()):
                    break
                moves = {me: sim_me(o[me]), them: sim_them(o[them])}
            value += standing(scratch.battle_state, team)
        if value > best_value:
            best, best_value = action, value
    return best


def play(job):
    """One side of one matchup, with and without lookahead, on the same seeds."""
    import torch
    from royalegym import make_env

    torch.set_num_threads(1)
    bot_path, deck, games, label, me_blue = job
    me, them = ("blue", "red") if me_blue else ("red", "blue")
    decks = [DECK, deck] if me_blue else [deck, DECK]
    env, scratch = make_env(deck=decks), make_env(deck=decks)
    out = {"label": label, "plain": [], "lookahead": []}
    for seed in range(games // 2):
        for mode in ("plain", "lookahead"):
            bot, opp = load(bot_path, seed), load(str(RULER), 10_000 + seed)
            sim_me, sim_them = load(bot_path, 20_000 + seed), load(str(RULER), 30_000 + seed)
            obs, _ = env.reset(seed=seed)
            while env.agents:
                mine = (choose(env, scratch, obs, me, them, bot, sim_me, sim_them) if mode == "lookahead"
                        else bot(obs[me]))
                obs, _r, _t, _tr, _i = env.step({me: mine, them: opp(obs[them])})
            state = env.battle_state
            team = 0 if me_blue else 1
            out[mode].append(0.5 if state.winner not in (0, 1) else float(state.winner == team))
    env.close()
    scratch.close()
    return out


def main():
    global HORIZON, TOP_K, ROLLOUTS, SAMPLES          # set from the options; the forked workers see them
    args = argparse.ArgumentParser()
    args.add_argument("bot")
    args.add_argument("label")
    args.add_argument("--procs", type=int, default=12)
    args.add_argument("--games", type=int, default=GAMES_LOOKAHEAD)
    args.add_argument("--horizon", type=int, default=HORIZON)
    args.add_argument("--top-k", type=int, default=TOP_K)
    args.add_argument("--rollouts", type=int, default=ROLLOUTS)
    a = args.parse_args()
    HORIZON, TOP_K, ROLLOUTS = a.horizon, a.top_k, a.rollouts
    SAMPLES = max(SAMPLES, 4 * TOP_K)
    started = time.time()
    jobs = [(a.bot, deck, a.games, name, side) for deck, name in zip(field_decks(), field_names())
            for side in (True, False)]
    with Pool(max(1, min(a.procs, len(jobs)))) as pool:
        halves = pool.map(play, jobs, chunksize=1)
    table = {}
    for half in halves:
        row = table.setdefault(half["label"], {"plain": [], "lookahead": []})
        row["plain"] += half["plain"]
        row["lookahead"] += half["lookahead"]
    print(f"--- lookahead {a.label}: {a.games} games per deck ---")
    print(f"{'opponent':14} {'plain':>6} {'lookahead':>9}")
    for name, row in table.items():
        row["plain"], row["lookahead"] = np.mean(row["plain"]), np.mean(row["lookahead"])
        print(f"{name:14} {row['plain']:6.2f} {row['lookahead']:9.2f}")
    plain = float(np.mean([r["plain"] for r in table.values()]))
    ahead = float(np.mean([r["lookahead"] for r in table.values()]))
    print(f"field score: plain {plain:.3f}, lookahead {ahead:.3f}  ({(time.time() - started) / 60:.0f} min)")
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out = EVAL_DIR / f"lookahead_{a.label}.json"   # the driver puts the settings in the label
    out.write_text(json.dumps({"label": a.label, "bot": a.bot, "plain": plain, "lookahead": ahead,
                               "settings": {"samples": SAMPLES, "top_k": TOP_K, "rollouts": ROLLOUTS,
                                            "horizon": HORIZON},
                               "decks": {k: {kk: float(vv) for kk, vv in v.items()} for k, v in table.items()}},
                              indent=1))
    print("written:", out)


if __name__ == "__main__":
    main()
