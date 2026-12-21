"""Compare four strategy searches. Run a synthetic demo unless --hog and --bot are supplied."""

import argparse
import json
from pathlib import Path

from flow_search.demo import Demo
from flow_search.experiment import Settings, run


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--hog", type=Path, help="Training directory containing v2_config.py")
    parser.add_argument("--bot", type=Path, help="Frozen actor checkpoint directory")
    parser.add_argument("--rounds", type=int, default=4, help="Search rounds per method")
    parser.add_argument("--batch", type=int, default=8, help="Strategies evaluated per round")
    parser.add_argument("--seed", type=int, default=42, help="Proposal generator seed")
    parser.add_argument("--search-pairs", type=int, default=4, help="Search seed pairs per deck")
    parser.add_argument("--pairs", type=int, default=50, help="Final seed pairs per deck")
    args = parser.parse_args()
    if bool(args.hog) != bool(args.bot):
        parser.error("Supply --hog and --bot together for simulator mode.")
    if min(args.rounds, args.batch, args.search_pairs, args.pairs) < 1 or args.seed < 0:
        parser.error("Counts must be positive and the seed nonnegative.")
    if args.search_pairs > Settings.test_seed - Settings.search_seed:
        parser.error("The search seeds would overlap the final evaluation seeds.")
    return args


def main():
    args = parse_args()
    if args.hog:
        from flow_search.simulator import Simulator

        evaluator = Simulator(args.hog, args.bot, args.search_pairs, args.pairs)
    else:
        evaluator = Demo()

    settings = Settings(seed=args.seed, rounds=args.rounds, batch=args.batch)
    for record in run(evaluator, settings):
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
