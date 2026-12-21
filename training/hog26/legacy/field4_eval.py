"""Field step 4: how a bot does against each of the 12 field decks and against hog_v1.

usage: python field4_eval.py BOT [GAMES_PER_MATCHUP] [LABEL]
       e.g. python field4_eval.py runs/hog_v1 100 hog_v1
            python field4_eval.py runs/field_kl_med 100 kl_med     (a run folder plays its newest checkpoint)

BOT always plays Hog 2.6. Matchups: the field clone playing each of the 12 field decks, and hog_v1 (Hog 2.6
mirror). Each matchup plays GAMES_PER_MATCHUP games (default 100): half with BOT on each side, the same
battle seeds both ways round. Matchups run in parallel on CPU cores. Writes runs/field/eval_<LABEL>.json.
"""
import json
import sys
from multiprocessing import Pool

from common import DECK, RUNS

FIELD = RUNS / "field" / "clone"
HOG_V1 = RUNS / "hog_v1"


def player(path):
    from royalegym import CallableOpponent
    from royalelearn import Learner

    bot = Learner.load_policy(str(path))
    return CallableOpponent(lambda obs, mask: bot(obs))


def matchup(job):
    """Wins/losses/draws of BOT (Hog 2.6) against OPPONENT playing deck."""
    import torch
    from royalegym import Winner, make_env
    from royalegym.evaluate import play_one

    torch.set_num_threads(1)
    bot_path, opponent_path, deck, games, label = job
    me, them = player(bot_path), player(opponent_path)
    score = {"label": label, "wins": 0, "losses": 0, "draws": 0, "undecided": 0, "crowns": 0}
    for me_blue in (True, False):
        env = make_env(deck=[DECK, deck] if me_blue else [deck, DECK])
        for game in range(games // 2):
            blue, red = (me, them) if me_blue else (them, me)
            winner, _ticks, margin = play_one(env, blue, red, seed=game)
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


def main():
    bot = sys.argv[1]
    games = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    label = sys.argv[3] if len(sys.argv) > 3 else bot.rstrip("/").split("/")[-1]
    field = json.loads((RUNS / "field" / "decks.json").read_text())["field"]
    jobs = [(bot, FIELD, entry["deck"], games, entry["archetype"]) for entry in field]
    jobs.append((bot, HOG_V1, DECK, games, "hog_v1 (mirror)"))
    with Pool(len(jobs)) as pool:
        scores = pool.map(matchup, jobs)

    print(f"--- {bot}: {games} games per matchup ---")
    print(f"{'opponent':18} {'W':>3} {'L':>3} {'D':>3} {'score':>6} {'crowns/game':>11}")
    total = 0.0
    for s in scores:
        played = s["wins"] + s["losses"] + s["draws"] + s["undecided"]
        s["score"] = (s["wins"] + 0.5 * s["draws"]) / played
        total += s["score"] if s["label"] != "hog_v1 (mirror)" else 0
        print(f"{s['label']:18} {s['wins']:3} {s['losses']:3} {s['draws']:3} {s['score']:6.2f} "
              f"{s['crowns'] / played:11.2f}")
    field_score = total / len(field)
    print(f"mean score against the 12 field decks: {field_score:.2f}  (0.5 = even)")
    out = RUNS / "field" / f"eval_{label}.json"
    out.write_text(json.dumps({"bot": bot, "games": games, "field_score": field_score, "matchups": scores},
                              indent=1))
    print("written:", out)


if __name__ == "__main__":
    main()
