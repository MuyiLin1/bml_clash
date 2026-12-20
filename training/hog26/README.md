# Hog 2.6 bot: copy the pros, then self-play

Uses RoyaleGym's own toolkit (pip: `royalegym[all]` = RoyaleSim engine + RoyaleLearn trainer + RoyaleImitate
copying + RoyaleViser viewer). Workflow from https://royalegym.github.io/RoyaleGym/clash-royale/cloning-a-bot/

1. `python step1_clone.py 20` (quick check), then `python step1_clone.py 1000`: replay pro Hog 2.6 matches, train a copy.
2. `python step2_test.py runs/clone_1000`: the copy against RoyaleGym's scripted bots.
3. `python step3_selfplay.py runs/clone_1000`: self-play from the copy on the GPU.

## Field phase: train against the 12 most common pro decks, kept close to pro play

`runs/hog_v1` is our best Hog 2.6 self-play bot (snapshot snap:v30, 31M steps), frozen read-only.
`add_probe.py runs/hog_v1` gave it the probe rows a warm start needs.

1. `python field1_decks.py`: the most common exact deck of each of the 12 most common archetypes
   (by win condition, 79% of decks) -> `runs/field/decks.json`.
2. `python field2_clone.py`: one "field clone" copying pros in 250 matches per field deck -> `runs/field/clone`.
3. `python field3_selfplay.py NAME KL_BUDGET [STEPS]`: self-play from hog_v1. Our seat always plays Hog 2.6;
   opponents are itself (20%), the field clone and the pro Hog clone playing the field decks (65%), and scripted
   bots (15%). A KL penalty toward `runs/clone_1000` holds the drift from pro play near KL_BUDGET nats per decision
   (hog_v1 is already about 1.0-1.5 from it).
4. `python field4_eval.py BOT [GAMES]`: BOT against the field clone on each of the 12 decks, and against hog_v1.

`bash run_field.sh` runs 2-4 unattended (in tmux): hog_v1's baseline, then KL budgets 0.5, 1.0, 0.25.

## v2: bigger networks, a fixed test, and an automatic plan

One driver runs everything in order inside tmux session `v2`; `bash ctl.sh` controls it (start, pause, resume,
`share N` to use at most N% of the machine, stop, status, dry). Progress and every score: `runs/v2/report.md`.

- `v2_config.py`: sizes (XS = today's 0.13M numbers, S 2.1M, M 5.9M, L 19.8M), variations, schedule, rules, limits.
- Step 1: `v2_speedtest.py` (how many runs at once), `v2_ruler.py` (fixed test opponent on held-out matches),
  `v2_pro_rates.py` (real Hog 2.6 win rates per deck), `v2_clone.py SIZE pro|field` (starting bots per size),
  and the existing bots scored with `v2_eval.py`.
- Step 2: `v2_selfplay.py RUN STEPS` (recipe in the run's name, e.g. `M-leash+towers-s1`), scored every 5M steps.
  2a picks the size, 2b tests leash/towers/batch/explore one at a time, 2c combines the helpful ones (40M),
  2d repeats the best with 2 more seeds and keeps training it until it stops improving (`v2_decide.py`).
- Step 3: `v2_lookahead.py BOT LABEL`: the same bot with and without a few seconds of lookahead.
- Overrule a decision: write it in `runs/v2/overrides.json`, e.g. `{"size": "M"}`.

Run from this folder with its own venv (`.venv`, Python 3.12). Outputs go to `runs/` (not in git).
