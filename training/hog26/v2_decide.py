"""The automatic decisions between stages. Writes runs/v2/decisions.json; run by the driver.

usage: python v2_decide.py 2a|2b|2c

  2a  network size: the size whose base run scores best against the 12 decks at 20M steps; a smaller size
      within 2 points (MARGIN) of the best wins instead, because it trains faster.
  2b  helpful variations: those whose 20M score beats the base run of the chosen size by 2 points or more.
      Then the combinations for 2c: every pair of the (up to) 3 best helpful variations, plus all 3 together;
      with one helpful variation, that one; with none, only the base run continues.
  2c  the best recipe: the highest 40M score among the base run and the combinations.

v3 (usage: python v2_decide.py 3a|3b|3c|look):
  3a  lane 2 at 40M against v2's recipe (XS-batch, the mean of its 3 seeds at 40M): the best batch size (8k or 16k
      if it beats 4k by 2 points, else 4k), and which of "lr" and "past" helps by 2 points. Combinations: the best
      batch size with each helpful extra and with both.
  3b  the XS recipe: the best 40M score among v2's recipe, lane 2 and the combinations.
  3c  the champion: the best of XS (that recipe), S-batch and M-batch+lr at 40M, a smaller size winning within 2
      points; the recipe at that size (M keeps "lr"), seed 0.
  look the lookahead setting with the best score.

To overrule: put the answer in runs/<plan>/overrides.json, e.g. {"size": "M"}, {"helpful": ["batch"]},
{"best": "M-batch+towers-s0"}; v3: {"xs_recipe": ["batch8k", "lr"]}, {"champion": "S-batch8k-s0"},
{"lookahead": [16, 4, 2]}. An override is used instead of the rule, and the report says so.
"""
import json
import sys
from itertools import combinations

from v2_config import (ASSETS, EVAL_DIR, LADDER, LANE1, LOOKAHEAD_GRID, MARGIN, STAGE_2A_STEPS, STAGE_2B_STEPS,
                       STAGE_2C_STEPS, V2, V2_TAGS, V3_BASELINE, V3_STEPS, mlabel, parse_run, run_name)

DECISIONS = V2 / "decisions.json"
OVERRIDES = V2 / "overrides.json"


def score(run, steps):
    path = EVAL_DIR / f"{run}@{mlabel(steps)}.json"
    return json.loads(path.read_text())["field_score"]


def v2_baseline():
    """v2's best recipe (XS-batch) at 40M: the mean of its 3 seeds."""
    scores = [json.loads((ASSETS / "evals" / f"{run}@040M.json").read_text())["field_score"] for run in V3_BASELINE]
    return sum(scores) / len(scores)


def load(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def main():
    stage = sys.argv[1]
    decisions, overrides = load(DECISIONS), load(OVERRIDES)
    if stage == "2a":
        scores = {size: score(run_name(size), STAGE_2A_STEPS) for size in LADDER}
        best = max(scores.values())
        chosen = next(size for size in LADDER if scores[size] >= best - MARGIN)
        decisions["2a"] = {"scores": scores, "rule": chosen}
        decisions["size"] = overrides.get("size", chosen)
    elif stage == "2b":
        size = decisions["size"]
        base = score(run_name(size), STAGE_2B_STEPS)
        scores = {tag: score(run_name(size, [tag]), STAGE_2B_STEPS) for tag in V2_TAGS}
        helpful = sorted((t for t in V2_TAGS if scores[t] >= base + MARGIN), key=lambda t: -scores[t])
        decisions["2b"] = {"base": base, "scores": scores, "rule": helpful}
        helpful = overrides.get("helpful", helpful)[:3]
        decisions["helpful"] = helpful
        combos = [list(c) for c in combinations(helpful, 2)] + ([helpful] if len(helpful) == 3 else [])
        decisions["combos"] = combos or ([helpful] if helpful else [])
    elif stage == "2c":
        size = decisions["size"]
        runs = [run_name(size)] + [run_name(size, combo) for combo in decisions["combos"]]
        scores = {run: score(run, STAGE_2C_STEPS) for run in runs}
        chosen = max(scores, key=scores.get)
        decisions["2c"] = {"scores": scores, "rule": chosen}
        decisions["best"] = overrides.get("best", chosen)
    elif stage == "3a":
        base = v2_baseline()
        scores = {run: score(run, V3_STEPS) for run in
                  ("XS-batch8k-s0", "XS-batch16k-s0", "XS-batch+lr-s0", "XS-batch+past-s0")}
        batches = {"batch": base, "batch8k": scores["XS-batch8k-s0"], "batch16k": scores["XS-batch16k-s0"]}
        best_batch = max(("batch8k", "batch16k"), key=batches.get)
        best_batch = best_batch if batches[best_batch] >= base + MARGIN else "batch"
        extras = [t for t in ("lr", "past") if scores[f"XS-batch+{t}-s0"] >= base + MARGIN]
        subsets = [[t] for t in extras] + ([extras] if len(extras) == 2 else [])
        combos = [[best_batch] + sub for sub in subsets if not (best_batch == "batch" and len(sub) == 1)]
        decisions["3a"] = {"v2_recipe_mean": base, "scores": scores, "best_batch": best_batch, "extras": extras}
        decisions["combos3"] = combos
    elif stage == "3b":
        candidates = {"XS-batch (v2, mean of 3 seeds)": (["batch"], v2_baseline())}
        for run in ["XS-batch8k-s0", "XS-batch16k-s0", "XS-batch+lr-s0", "XS-batch+past-s0"] + \
                [run_name("XS", c) for c in decisions["combos3"]]:
            candidates[run] = (parse_run(run)[1], score(run, V3_STEPS))
        chosen = max(candidates, key=lambda k: candidates[k][1])
        decisions["3b"] = {"scores": {k: v[1] for k, v in candidates.items()}, "rule": chosen}
        decisions["xs_recipe"] = overrides.get("xs_recipe", candidates[chosen][0])
        decisions["xs_score"] = candidates[chosen][1]
    elif stage == "3c":
        scores = {"XS": decisions["xs_score"], "S": score(LANE1[0], V3_STEPS), "M": score(LANE1[1], V3_STEPS)}
        best = max(scores.values())
        size = next(s for s in ("XS", "S", "M") if scores[s] >= best - MARGIN)
        tags = list(decisions["xs_recipe"]) + (["lr"] if size == "M" and "lr" not in decisions["xs_recipe"] else [])
        decisions["3c"] = {"scores": scores, "rule": size}
        decisions["champion"] = overrides.get("champion", run_name(size, tags, 0))
    elif stage == "look":
        results = {}
        for horizon, top_k, rollouts in LOOKAHEAD_GRID:
            path = EVAL_DIR / f"lookahead_XS-batch-s2_h{horizon}k{top_k}r{rollouts}.json"
            results[(horizon, top_k, rollouts)] = json.loads(path.read_text())["lookahead"]
        chosen = max(results, key=results.get)
        decisions["look"] = {"scores": {f"h{h}k{k}r{r}": v for (h, k, r), v in results.items()}, "rule": chosen}
        decisions["lookahead"] = overrides.get("lookahead", list(chosen))
    else:
        raise SystemExit(f"unknown stage {stage}")
    DECISIONS.write_text(json.dumps(decisions, indent=1))
    print(json.dumps(decisions, indent=1))


if __name__ == "__main__":
    main()
