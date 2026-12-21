"""Step 1a: how often real players with Hog 2.6 win against each of the 12 field decks (the "pro target").

usage: python v2_pro_rates.py [PROCESSES]

Reads every IL_Replay match. A match counts when one side played exactly Hog 2.6 and the other side's deck is
  - "exact": exactly that archetype's field deck (the deck our ruler plays), or
  - "type":  any deck of that archetype (same win condition), which has many more games.
The dataset follows tracked top players (the "team" side); their opponents are whoever the ladder matched.
So the rate is reported separately for Hog 2.6 on the tracked side ("pro") and on the other side ("ladder").
Writes runs/v2/pro_rates.json. CPU only, a few minutes.
"""
import json
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import pyarrow.parquet as pq
from royaleimitate.replays import CARD_NAMES, base_key

from common import DECK, REPLAYS
from v2_config import V2, field_decks, field_names

HOG = tuple(sorted(DECK))
ARCHETYPES = ["LavaHound", "Golem", "GiantSkeleton", "Graveyard", "Balloon", "Mortar", "Xbow",
              "GoblinBarrel", "GoblinDrill", "RoyalHogs", "BattleRam", "Giant", "HogRider"]


def archetype(deck):
    return next((card for card in ARCHETYPES if card in deck), "other")


def deck_of(players):
    if len(players) != 1:
        return None
    names = [CARD_NAMES.get(base_key(card["card_key"])) for card in players[0]["deck"]]
    return tuple(sorted(names)) if None not in names and len(set(names)) == 8 else None


def read_part(part):
    """[(hog_side, opponent deck, score for the Hog player)] for one parquet file."""
    out = []
    table = pq.ParquetFile(part)
    for batch in table.iter_batches(columns=["result", "payload_json"], batch_size=256):
        for result, text in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist()):
            battle = json.loads(text)["battle"]
            team = deck_of(battle.get("team", {}).get("players", []))
            opp = deck_of(battle.get("opponent", {}).get("players", []))
            team_score = 1.0 if result == "victory" else 0.0 if result == "defeat" else 0.5
            if team == HOG and opp is not None and opp != HOG:
                out.append(("pro", opp, team_score))
            if opp == HOG and team is not None and team != HOG:
                out.append(("ladder", team, 1.0 - team_score))
    return out


def main():
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    names, decks = field_names(), [tuple(sorted(d)) for d in field_decks()]
    parts = sorted(Path(REPLAYS).glob("replays/*.parquet"))
    with Pool(procs) as pool:
        rows = [row for part in pool.map(read_part, parts) for row in part]

    tally = defaultdict(lambda: [0, 0.0])        # (side, kind, archetype) -> [games, points]
    for side, opp, score in rows:
        kind_names = [("type", archetype(opp))]
        if opp in decks:
            kind_names.append(("exact", names[decks.index(opp)]))
        for kind, name in kind_names:
            for s in (side, "all"):
                tally[(s, kind, name)][0] += 1
                tally[(s, kind, name)][1] += score

    result = {}
    print(f"{'archetype':14} {'pro type':>15} {'pro exact':>15} {'all type':>15}   (win rate, games)")
    for name in names:
        entry = {}
        for side in ("pro", "ladder", "all"):
            for kind in ("type", "exact"):
                games, points = tally.get((side, kind, name), (0, 0.0))
                entry[f"{side}_{kind}"] = {"games": games, "score": points / games if games else None}
        result[name] = entry

        def cell(key):
            e = entry[key]
            return f"{e['score']:.2f} ({e['games']:5})" if e["games"] else "      -        "
        print(f"{name:14} {cell('pro_type'):>15} {cell('pro_exact'):>15} {cell('all_type'):>15}")
    out = V2 / "pro_rates.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print("written:", out)


if __name__ == "__main__":
    main()
