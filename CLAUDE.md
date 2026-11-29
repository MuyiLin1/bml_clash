# Clash Royale bot project: context for Claude

## Goal
Build a bot that plays Clash Royale well. The bot learns by playing itself millions of times, so it
needs a fast, accurate simulator of the game. Team: BruinML group (William Chang leads; Muyi, Ava, Alan).

## What is in this repo (bml_clash)
- `ClashAI/`: snapshot of vegetableleaf/ClashAI. Trains an X-Bow ("icebow") bot: imitation on pro replays,
  then PPO self-play (`pipeline/rl_royale.py`), on the public RoyaleSim engine (`pip install royalesim royalegym`,
  Rust, MIT). Also has an adapter that runs crforge behind the same interface (`pipeline/crforge_core.py`).
  RESULTS.md reports ladder trophies up to 14,060 and 33-43% win rates on Ranked. Checkpoints and datasets are
  not included. Its README says the run steps are untested on a clean install.
- `KataCR/`: computer vision (YOLOv8 unit detection) and an offline policy; the starting point for the CV track.
- `cr-memory-reader/`: reads the live game's memory on an emulator. Do not use it on real accounts without a
  team decision: it is the kind of tool anti-cheat bans for.
- `clash-bot/`: William's simulator (`clash-bot/clashsim/`), the IL_Replay replay-check pipeline (`clash-bot/pipeline/`),
  cluster setup scripts (`clash-bot/setup/`) and tests. Run its commands from inside `clash-bot/`.

## William's simulator
- `clashsim/` is William's Python simulator: 20 ticks a second, 92 cards from October 2023 data, only
  two spells (Fireball, The Log), no evolutions, heroes or champion abilities. About 0.3-0.4 s for one
  4-minute match on one CPU core.
- `viewer/` holds browser viewers for simulator logs (`index.html`) and a sandbox (`arena_test_bench.html`).
- `pipeline/` checks the simulator against real pro matches from the IL_Replay dataset
  (huggingface.co/datasets/VanguardX101/IL_Replay, 252k matches, Parquet).

## Dataset facts (checked)
- Two tables joined on `replay_tag`: `replays` (result, crowns, decks inside `payload_json`) and
  `actions` (one row for each card play or champion ability).
- `replay_tick_20hz` uses the same 0.05 s tick as clashsim; `native_x`/`native_y` are thousandths
  of a tile (divide by 1000 to get clashsim units).
- Evolved cards appear as `<key>-ev1` in decks; whether a play was the evolved form is mostly
  `unknown`, so a simulator must count evolution cycles itself.
- Not yet checked on real files: exact deck layout in `payload_json`; which side is at the bottom
  (the code infers it); tower level in ranked play.

## Plan
The full plan, including step-by-step instructions for Claude Code, is the team doc
https://claude.ai/artifact/4uZQucaiF28wPMQ16guWpG. Step-by-step setup for Claude Code: CLAUDE_CODE_SETUP.md.

1. Now: set up the cluster, download the dataset, run the coverage report and the replay check
   (commands below). This is CPU work, no GPU needed.
2. Get ClashAI's smoke run working on RoyaleSim, and test crforge (github.com/voonhous/crforge): a Java simulator that reads the game's own data
   files and claims tick-exact agreement with recorded battles, about 127k steps a second. If it
   supports our cards, use it for self-play and keep clashsim as the research engine. If not,
   extend clashsim in the order `unlock_order.csv` gives, starting by moving special abilities
   into a lookup table of small functions so evolutions and champions can be added as entries.
3. Later: train an evaluation model and imitation policy on the GPU, then self-play.
- Engines to compare: clashsim (simple, ours); RoyaleSim (pip, 145 cards + 42 evolved forms, its docs report
  56.5% of non-tower units within a quarter tile of their real position); crforge (Java, claims tick-exact).
- Not usable on our Linux cluster: FirstLight_CR (needs Windows, rooted MuMu and a Null's Royale APK).

## Commands (from inside clash-bot/)
```bash
bash setup/remote_setup.sh                      # once: venv, packages, all tests
source .venv/bin/activate
python -m pipeline.download --root $DATA_ROOT
python -m pipeline.coverage --root $DATA_ROOT --out runs/coverage
python -m pipeline.verify  --root $DATA_ROOT --replays runs/coverage/supported_replays.parquet \
       --out runs/verify_001 --limit 2000 --record 10
python tests/test_engine.py && python tests/test_pipeline.py   # before every push
```
Long jobs: `sbatch setup/job.slurm <command>` with SLURM, otherwise inside `tmux`.

## After the first real run, check
- `runs/coverage/summary.json`: `decks_not_parsed` near 0 (otherwise fix `parse_decks` in `pipeline/replays.py`).
- `runs/verify_001/summary.json`: `low_orientation_confidence` near 0; compare `result_agreement`
  with `majority_baseline`.

## Rules
- Never commit `data/`, `runs/` or credentials.
- Ask before fetching game files or automating the real game (Supercell terms of service).
