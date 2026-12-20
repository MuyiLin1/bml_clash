"""Writes runs/v2/report.md: where the plan is, and every score so far. The driver runs it after each task.

usage: python v2_report.py
"""
import json
import re
import time

from v2_config import ASSETS, EVAL_DIR, PLAN, V2, field_names

# In v3's report: v2's reference bots, scored on the same test (same ruler), for comparison.
V2_ROWS = ["base_pro_hog", "base_hog_v1", "XS-base-s0@040M", "S-base-s0@020M", "M-base-s0@020M",
           "XS-batch-s0@040M", "XS-batch-s1@040M", "XS-batch-s2@040M"]

LABEL = re.compile(r"^(?P<run>.+)@(?P<n>\d+)(?P<unit>[Mk])$")


def load(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def pct(x):
    return "-" if x is None else f"{100 * x:.0f}"


def main():
    names = field_names()
    state, decisions, overrides = load(V2 / "state.json"), load(V2 / "decisions.json"), load(V2 / "overrides.json")
    pro, speed = load(V2 / "pro_rates.json"), load(V2 / "speed.json")
    evals = {}
    if PLAN == "v3":
        for label in V2_ROWS:
            path = ASSETS / "evals" / f"{label}.json"
            if path.is_file():
                evals[f"v2: {label}"] = json.loads(path.read_text())
    evals.update({p.stem: json.loads(p.read_text()) for p in sorted(EVAL_DIR.glob("*.json"))
                  if not p.stem.startswith("lookahead_")})
    lines = [f"# {PLAN} training report  ({time.strftime('%Y-%m-%d %H:%M')})", ""]

    lines += ["## Status", ""]
    if state:
        lines.append(f"- {'PAUSED' if state.get('paused') else 'running'}; share {state.get('share')}%; "
                     f"training jobs allowed at once: {state.get('gpu_slots')}")
        lines.append(f"- tasks: {state.get('done', 0)} done, {len(state.get('running', []))} running, "
                     f"{state.get('pending', 0)} waiting, {len(state.get('failed', []))} failed")
        for task in state.get("running", []):
            lines.append(f"  - running: `{task}`")
        for task in state.get("failed", []):
            lines.append(f"  - **failed**: `{task}` (log: runs/v2/logs/{task}.log)")
    lines.append("")

    lines += ["## Scores (win % with Hog 2.6; 100 games per deck, ~±10 per deck, ~±3 on the field average)", ""]
    header = ["bot", "field avg", "hog_v1", "pro_hog", "scripted"] + names
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * len(header))
    if pro:
        row = ["**pro target** (real games, Hog 2.6 vs that archetype)", "", "", "", ""]
        row += [pct(pro[n]["pro_type"]["score"]) for n in names]
        lines.append("| " + " | ".join(row) + " |")
    for label, e in evals.items():
        m = e["matchups"]
        row = [label, f"**{pct(e['field_score'])}**", pct(m["hog_v1"]["score"]), pct(m["pro_hog"]["score"]),
               pct(e["scripted_score"])] + [pct(m[n]["score"]) for n in names]
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    curves = {}
    for label, e in evals.items():
        match = LABEL.match(label)
        if match:
            steps = int(match["n"]) * (1_000_000 if match["unit"] == "M" else 1000)
            curves.setdefault(match["run"], {})[steps] = e["field_score"]
    if curves:
        lines += ["## Progress curves (field avg win % after each 5M steps)", ""]
        for run, points in sorted(curves.items()):
            lines.append(f"- `{run}`: " + "  ".join(f"{m / 1e6:g}M {pct(s)}" for m, s in sorted(points.items())))
        lines.append("")

    looks = [json.loads(p.read_text()) for p in sorted(EVAL_DIR.glob("lookahead_*.json"))]
    if looks:
        lines += ["## Lookahead (field avg win %, same games with and without)", ""]
        for e in looks:
            lines.append(f"- `{e['label']}`: plain {pct(e['plain'])}, lookahead {pct(e['lookahead'])}")
        lines.append("")

    lines += ["## Decisions", ""]
    if speed:
        lines.append(f"- speed test: {speed['max_at_once']} training runs at once (tested up to "
                     f"{speed['tested_up_to']})")
    for key, text in (("size", "network size"), ("helpful", "helpful variations"), ("combos", "combinations"),
                      ("best", "best recipe"), ("combos3", "lane 2 combinations"), ("xs_recipe", "best XS recipe"),
                      ("champion", "champion"), ("lookahead", "lookahead setting (horizon, favourites, futures)")):
        if key in decisions:
            note = " (**override**)" if key in overrides else ""
            lines.append(f"- {text}: `{decisions[key]}`{note}")
    for stage in ("2a", "2b", "2c", "3a", "3b", "3c", "look"):
        if stage in decisions:
            lines.append(f"- stage {stage} details: `{json.dumps(decisions[stage])}`")
    (V2 / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
