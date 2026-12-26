"""Match each candidate to the first actor by deck, seat and seed."""

import json
import sys
from pathlib import Path


def compare(lines):
    scores = {}
    for line in lines:
        block = json.loads(line)
        games = scores.setdefault(block["actor"], {})
        for row in block["games"]:
            key = row["deck"], row["blue"], row["seed"]
            if key in games or row["score"] not in (0, 0.5, 1):
                raise ValueError(f"Duplicate or invalid result for {key}")
            games[key] = row["score"]
    if len(scores) < 2:
        raise ValueError("Need a baseline and a candidate")
    baseline = next(iter(scores.values()))
    for name, games in scores.items():
        if not games or games.keys() != baseline.keys():
            raise ValueError(f"Incomplete paired panel for {name}")
        changes = [games[key] - baseline[key] for key in games]
        yield {
            "actor": name,
            "games": len(games),
            "score_pct": 100 * sum(games.values()) / len(games),
            "delta_points": 100 * sum(changes) / len(games),
            "better": sum(d > 0 for d in changes),
            "worse": sum(d < 0 for d in changes),
        }


if __name__ == "__main__":
    with Path(sys.argv[1]).open() as source:
        print(json.dumps(list(compare(source)), indent=2))
