"""Field step 1: pick the opponent decks ("the field") from the pro replays.

usage: python field1_decks.py

Reads every IL_Replay match, sorts each player's deck into an archetype by its win condition, and for
each of the 12 most common archetypes keeps its most common exact deck. Writes runs/field/decks.json,
which the other field_* scripts read. Takes a few minutes on 12 CPU cores; no GPU.
"""
import json
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import pyarrow.parquet as pq
from royaleimitate.replays import CARD_NAMES, _battle_env, base_key

from common import DECK, REPLAYS, RUNS, build_env

# Win conditions, checked in this order: a deck holding two (LavaHound + Balloon) is the first one's.
ARCHETYPES = ["LavaHound", "Golem", "GiantSkeleton", "Graveyard", "Balloon", "Mortar", "Xbow",
              "GoblinBarrel", "GoblinDrill", "RoyalHogs", "BattleRam", "Giant", "HogRider"]
TOP = 12
OUT = RUNS / "field" / "decks.json"


def archetype(deck):
    return next((card for card in ARCHETYPES if card in deck), "other")


def read_part(part):
    """Every player's deck in one parquet file, as engine names (None for an unknown card)."""
    decks = []
    table = pq.ParquetFile(part)
    for batch in table.iter_batches(columns=["payload_json"], batch_size=256):
        for text in batch.column(0).to_pylist():
            battle = json.loads(text)["battle"]
            for side in ("team", "opponent"):
                players = battle.get(side, {}).get("players", [])
                if len(players) != 1:
                    continue
                names = [CARD_NAMES.get(base_key(card["card_key"])) for card in players[0]["deck"]]
                decks.append(tuple(sorted(names)) if None not in names and len(set(names)) == 8 else None)
    return decks


def main():
    catalogue = frozenset(card.name for card in _battle_env(build_env()).engine.cards())
    parts = sorted(Path(REPLAYS).glob("replays/*.parquet"))
    with Pool(12) as pool:
        decks = [deck for part in pool.map(read_part, parts) for deck in part]
    total = len(decks)
    usable = [deck for deck in decks if deck is not None and set(deck) <= catalogue]
    print(f"{total} player decks, {len(usable)} with every card in the engine")

    by_type = Counter(archetype(deck) for deck in usable)
    exact = Counter(usable)
    chosen = []
    for name, count in by_type.most_common():
        if name == "other" or len(chosen) == TOP:
            continue
        top_deck, top_count = next((d, c) for d, c in exact.most_common() if archetype(d) == name)
        chosen.append({"archetype": name, "share": count / len(usable), "players": count,
                       "deck": list(top_deck), "deck_players": top_count})
    covered = sum(entry["share"] for entry in chosen)

    print(f"{'archetype':14} {'share':>6} {'top deck plays':>14}  deck")
    for entry in chosen:
        print(f"{entry['archetype']:14} {entry['share']:6.1%} {entry['deck_players']:14}  "
              f"{' '.join(entry['deck'])}")
    print(f"the {len(chosen)} archetypes cover {covered:.1%} of usable decks "
          f"('other' {by_type['other'] / len(usable):.1%}); Hog 2.6 itself: "
          f"{exact[tuple(sorted(DECK))]} players")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"covered": covered, "field": chosen}, indent=1))
    print("written:", OUT)


if __name__ == "__main__":
    main()
