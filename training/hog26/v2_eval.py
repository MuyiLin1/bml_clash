"""The fixed test: score one bot the same way every time.

usage: python v2_eval.py BOT LABEL [--procs N]
       e.g. python v2_eval.py runs/v2/runs/S-base-s0/at/005M S-base-s0@005M --procs 12

BOT plays Hog 2.6 in every game. Matchups (v2_config.py sets the game counts):
  - the ruler playing each of the 12 field decks          -> "field score", the main number
  - hog_v1 and the pro Hog copy (runs/clone_1000), Hog 2.6 mirror
  - RoyaleGym's scripted bots defend, push and patient, Hog 2.6 mirror
Each matchup is played half with BOT on each side, with the same battle seeds both ways round. Games are spread
over N processes; the result does not depend on N (every game has its own fixed seed).
Writes runs/v2/evals/<LABEL>.json.
"""
import argparse
import json
import time
from multiprocessing import Pool

from common import DECK, RUNS
from v2_config import (EVAL_DIR, GAMES_FIELD, GAMES_MIRROR, GAMES_SCRIPTED, RULER, field_decks,
                       field_names)

SIDES = (True, False)     # BOT on blue, BOT on red


def player(spec):
    """An Opponent for royalegym's play_one: a saved bot folder, or "scripted:<name>"."""
    if spec.startswith("scripted:"):
        from royalegym import ladder

        return dict(ladder())[spec.split(":", 1)[1]]
    from royalegym import CallableOpponent
    from royalelearn import Learner

    bot = Learner.load_policy(spec)
    return CallableOpponent(lambda obs, mask: bot(obs))


def play_side(job):
    """BOT against one opponent from one side: wins, losses, draws, undecided, crown margin."""
    import torch
    from royalegym import Winner, make_env
    from royalegym.evaluate import play_one

    torch.set_num_threads(1)
    bot, opponent, deck, games, label, me_blue = job
    me, them = player(bot), player(opponent)
    env = make_env(deck=[DECK, deck] if me_blue else [deck, DECK])
    score = {"label": label, "wins": 0, "losses": 0, "draws": 0, "undecided": 0, "crowns": 0}
    for seed in range(games // 2):
        blue, red = (me, them) if me_blue else (them, me)
        winner, _ticks, margin = play_one(env, blue, red, seed=seed)
        score["crowns"] += margin if me_blue else -margin
        if winner is None:
            score["undecided"] += 1
        elif winner == Winner.DRAW:
            score["draws"] += 1
        elif (winner == Winner.BLUE) == me_blue:
            score["wins"] += 1
        else:
            score["losses"] += 1
    env.close()
    return score


def matchups(bot):
    jobs = [(bot, str(RULER), deck, GAMES_FIELD, name) for deck, name in zip(field_decks(), field_names())]
    jobs.append((bot, str(RUNS / "hog_v1"), DECK, GAMES_MIRROR, "hog_v1"))
    jobs.append((bot, str(RUNS / "clone_1000"), DECK, GAMES_MIRROR, "pro_hog"))
    jobs += [(bot, s, DECK, GAMES_SCRIPTED, s.split(":")[1]) for s in ("scripted:defend", "scripted:push",
                                                                     "scripted:patient")]
    return jobs


def main():
    args = argparse.ArgumentParser()
    args.add_argument("bot")
    args.add_argument("label")
    args.add_argument("--procs", type=int, default=12)
    a = args.parse_args()
    started = time.time()
    # One job per matchup and side, longest first, so the processes finish together.
    jobs = [(*job, side) for job in matchups(a.bot) for side in SIDES]
    jobs.sort(key=lambda job: -job[3])
    with Pool(max(1, min(a.procs, len(jobs)))) as pool:
        halves = pool.map(play_side, jobs, chunksize=1)

    results = {}
    for half in halves:
        total = results.setdefault(half["label"], {"wins": 0, "losses": 0, "draws": 0, "undecided": 0,
                                                   "crowns": 0})
        for key in total:
            total[key] += half[key]
    for r in results.values():
        r["games"] = r["wins"] + r["losses"] + r["draws"] + r["undecided"]
        r["score"] = (r["wins"] + 0.5 * r["draws"]) / r["games"]
    names = field_names()
    field_score = sum(results[n]["score"] for n in names) / len(names)
    scripted = sum(results[n]["score"] for n in ("defend", "push", "patient")) / 3

    print(f"--- {a.label}: {a.bot} ---")
    print(f"{'opponent':12} {'W':>4} {'L':>4} {'D':>3} {'score':>6} {'crowns/game':>11}")
    for label, r in results.items():
        print(f"{label:12} {r['wins']:4} {r['losses']:4} {r['draws']:3} {r['score']:6.2f} "
              f"{r['crowns'] / r['games']:11.2f}")
    print(f"field score (mean of the 12 decks): {field_score:.3f}   scripted mean: {scripted:.3f}   "
          f"({(time.time() - started) / 60:.1f} min)")
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out = EVAL_DIR / f"{a.label}.json"
    out.write_text(json.dumps({"label": a.label, "bot": a.bot, "field_score": field_score,
                               "scripted_score": scripted, "matchups": results}, indent=1))
    print("written:", out)


if __name__ == "__main__":
    main()
