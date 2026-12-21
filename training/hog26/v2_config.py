"""Settings for the v2 and v3 plans: network sizes, run recipes, test sizes, decision rules and machine limits.

V2_PLAN picks the plan (ctl.sh sets v3). v2 wrote under runs/v2/ (finished Dec 6; its ruler, starting bots and
runs are reused, never written). v3 writes under runs/v3/. To overrule an automatic decision while the driver
runs, edit runs/v3/overrides.json (see v2_decide.py), not this file.

A run's whole recipe is in its name, so every script agrees on it without a shared state file:
    <SIZE>-<tags>-s<SEED>      e.g. "S-base-s0", "M-leash+towers-s1"
"""
import json
import os
from pathlib import Path

from common import RUNS

PLAN = os.environ.get("V2_PLAN", "v2")
# V2_ROOT moves everything to another folder; V2_QUICK=1 shrinks the whole plan to minutes (both: testing only).
V2 = Path(os.environ.get("V2_ROOT", RUNS / PLAN))
QUICK = bool(os.environ.get("V2_QUICK"))
ASSETS = RUNS / "v2"           # v2's ruler, starting bots and finished runs: read by v3, never written
V2_RUN_DIR = ASSETS / "runs"
FROZEN = V2 / "frozen"         # v3: read-only copies of finished bots, used as opponents (see v3_freeze.py)
RUN_DIR = V2 / "runs"          # one folder per self-play run
EVAL_DIR = V2 / "evals"        # one JSON per scored bot
DONE_DIR = V2 / "done"         # one empty file per finished driver task

# --- Network sizes: (channels, residual blocks, critic hidden width). Actor sizes measured on the cluster.
SIZES = {
    "XS": (32, 2, 64),      # 0.13M numbers: today's network (RoyaleLearn's default)
    "S": (128, 6, 256),     # 2.1M
    "M": (192, 8, 256),     # 5.9M
    "L": (256, 16, 512),    # 19.8M
}
SIZE_ORDER = ["XS", "S", "M", "L"]
# The sizes the plan tests (stage 2a). Option B: XS, S, M. Option C later: add "L".
LADDER = ["XS", "S", "M"]

# --- Starting bots. XS reuses the bots we already have; the others are built by v2_clone.py.
PRO_DEMOS = RUNS / "demos_1000"           # 1000 pro Hog 2.6 matches, already replayed
FIELD_DEMOS = RUNS / "field" / "demos"    # 250 pro matches for each of the 12 field decks, already replayed
RULER = (V2 if PLAN == "v2" else ASSETS) / "ruler"   # the fixed test opponent: see v2_ruler.py


def clone_paths(size):
    """(pro Hog 2.6 copy, 12-deck field copy) for a network size."""
    if size == "XS":
        return RUNS / "clone_1000", RUNS / "field" / "clone"
    root = (V2 if PLAN == "v2" else ASSETS) / "clones" / size
    return root / "pro", root / "field"


def demo_dir(root):
    """The shard folder from_replays wrote under root (one subfolder holding manifest.json)."""
    found = [p for p in Path(root).iterdir() if (p / "manifest.json").is_file()]
    if len(found) != 1:
        raise SystemExit(f"expected one demonstration folder under {root}, found {found}")
    return found[0]


def field_decks():
    return [entry["deck"] for entry in json.loads((RUNS / "field" / "decks.json").read_text())["field"]]


def field_names():
    return [entry["archetype"] for entry in json.loads((RUNS / "field" / "decks.json").read_text())["field"]]


# --- Variations: each is one tag in a run's name.
VARIATIONS = {
    "leash": "KL penalty toward the pro copy of the same size, budget 2.5 nats",
    "towers": "tower-damage reward weight 0.5 instead of RoyaleLearn's default 0.1",
    "batch": "4,096 decisions per update instead of 1,024",
    "batch8k": "8,192 decisions per update",
    "batch16k": "16,384 decisions per update",
    "lr": "half the learning rate (1e-4 instead of 2e-4): smaller, calmer updates",
    "explore": "exploration bonus (entropy) held at 0.01 instead of fading to 0.003",
    "past": "a third of the pool battles against frozen finished bots of the same size, Hog 2.6 mirror",
}
TAG_ORDER = ["leash", "towers", "batch", "batch8k", "batch16k", "lr", "explore", "past"]
V2_TAGS = ["leash", "towers", "batch", "explore"]               # what v2 stage 2b tested
BATCH = {"batch": 4096, "batch8k": 8192, "batch16k": 16384}   # decisions per update; 1,024 without a tag
LEASH_BUDGET = 2.5
LOW_LR = 1e-4


def run_name(size, tags=(), seed=0):
    tags = [t for t in TAG_ORDER if t in tags]
    return f"{size}-{'+'.join(tags) or 'base'}-s{seed}"


def parse_run(name):
    """(size, tags, seed) from a run name."""
    size, tags, seed = name.split("-")
    return size, ([] if tags == "base" else tags.split("+")), int(seed[1:])


# --- Training schedule (in decisions, the count the logs print as "steps").
CHUNK = 5_000_000                # train this much, score the bot, carry on
STAGE_2A_STEPS = 20_000_000      # size ladder
STAGE_2B_STEPS = 20_000_000      # single variations
STAGE_2C_STEPS = 40_000_000      # combinations
CHAMPION_CAP = 200_000_000       # the champion stops here at the latest...
PLATEAU_CHUNKS = 3               # ...or once this many chunks in a row fail to beat its best score
PLATEAU_GAIN = 0.01              #    by at least this much
SEEDS_2D = (1, 2)                # extra random starts of the best recipe

# Who the learner meets in training: (itself, the 12-deck field copy, scripted bots).
MIX = (0.25, 0.60, 0.15)
SCRIPTED = ("scripted:defend", "scripted:push", "scripted:patient")
N_ENVS = 32                      # battles at once per run
# Network maths: "float32" everywhere, or "bfloat16" for the network body with the move-choosing layer kept in
# float32 (RoyaleLearn's own default). V2_PRECISION overrides it (for testing).
PRECISION = os.environ.get("V2_PRECISION", "float32")

# --- The fixed test (v2_eval.py). Each matchup is played half from each side with the same seeds.
GAMES_FIELD = 100                # per field deck, against the ruler
GAMES_MIRROR = 100               # against hog_v1 and against the pro Hog copy
GAMES_SCRIPTED = 40              # against each scripted bot
GAMES_LOOKAHEAD = 40             # per field deck in v2_lookahead.py

# --- Decision rules (v2_decide.py). Scores are 0..1; 0.02 = 2 points.
MARGIN = 0.02

# --- Machine limits (v2_driver.py). Share = the % of the machine we may use: `bash ctl.sh share 50`.
TOTAL_CORES = 24
CORES_PER_RUN = 4 if PLAN == "v3" else 5   # cores a training run is budgeted (simulator loop + network threads)
TRAIN_THREADS = 4
MAX_GPU_JOBS = 5 if PLAN == "v3" else 3   # hard cap on training/copying jobs at once (v2: the speed test lowers it)
MIN_FREE_RAM_GB = 8              # no new job starts below this
GPU_MB = {"XS": 1500, "S": 4500, "M": 8500, "L": 12500}  # GPU memory a job needs (measured: L copying 11.5 GB)
# Training memory grows with the batch (decisions per update). Measured Dec 6: S 7.4 GB and M 10.2 GB at 4,096;
# XS 1.8 GB at 8,192 and 3.3 GB at 16,384.
GPU_MB_PER_1024 = {"XS": 200, "S": 1200, "M": 900, "L": 1500}
MAX_BIG_JOBS = 1                 # S/M/L training at once: GPU-bound, so two only halve each other's speed


def gpu_need(size, tags=()):
    """GPU memory (MB) a training run of this size and recipe needs."""
    batch = next((BATCH[t] for t in tags if t in BATCH), 1024)
    return GPU_MB[size] + (batch // 1024 - 1) * GPU_MB_PER_1024[size]
RULER_PER_DECK = 250
NICE_LOW = 10                    # the CPU priority `bash ctl.sh priority low` gives our jobs (0 = normal)

# --- v3 (Dec 6): bigger networks trained properly, the batch idea pushed further, frozen opponents, lookahead.
V3_STEPS = 40_000_000
V3_BASELINE = ["XS-batch-s0", "XS-batch-s1", "XS-batch-s2"]   # v2's best recipe, 3 seeds, scored at 40M
LANE1 = ["S-batch-s0", "M-batch+lr-s0"]    # the bigger networks with the batch fix (M also calmer)
# Frozen opponents per size for the "past" tag: (name, source). Sources are v2 bot folders, run folders (their
# newest checkpoint) or v3 runs' saved bots. v3_freeze.py writes each to runs/v3/frozen/<name>/.
FROZEN_SOURCES = {
    "XS": [("hog_v1", RUNS / "hog_v1"), ("kl_tight", RUNS / "field_kl_tight"),
           ("XS_base_40M", V2_RUN_DIR / "XS-base-s0" / "at" / "040M")]
          + [(f"XS_batch_s{i}_40M", V2_RUN_DIR / f"XS-batch-s{i}" / "at" / "040M") for i in range(3)],
    "S": [("S_base_20M", V2_RUN_DIR / "S-base-s0" / "at" / "020M")],
    "M": [("M_base_20M", V2_RUN_DIR / "M-base-s0" / "at" / "020M")],
}
# Lane 1's finished bots join their size's frozen opponents once they exist (frozen by a driver task).
EXTRA_FROZEN = {
    "S": [("S_batch_40M", RUN_DIR / "S-batch-s0" / "at" / "040M")],
    "M": [("M_batch_lr_40M", RUN_DIR / "M-batch+lr-s0" / "at" / "040M")],
}
CONTINUED_FROM_V2 = {"S-base-s0"}   # v3 carries these v2 runs on in their v2 folder (20M -> 40M)


def run_dir(name):
    """Where a run's folder is: v2's for a run v3 carries on, else this plan's."""
    return V2_RUN_DIR / name if PLAN == "v3" and name in CONTINUED_FROM_V2 else RUN_DIR / name


def past_names(size):
    """The frozen opponents of a size that exist (written by v3_freeze.py)."""
    return [name for name, _ in FROZEN_SOURCES.get(size, []) + EXTRA_FROZEN.get(size, [])
            if (FROZEN / name / "actor.safetensors").is_file()]


LOOKAHEAD_GRID = [   # (horizon decisions, favourites, futures per favourite); v2 used (8, 4, 2): +9 points
    (8, 4, 2), (16, 4, 2), (8, 8, 2), (8, 4, 4), (16, 8, 4)]
SPEED_STEPS, SPEED_WARMUP = 150_000, 30_000

if QUICK:   # a miniature of the whole plan, to test the machinery end to end (never for results)
    PRO_DEMOS = FIELD_DEMOS = RUNS / "demos_20"
    CHUNK, STAGE_2A_STEPS, STAGE_2B_STEPS, STAGE_2C_STEPS, CHAMPION_CAP = 20_000, 40_000, 40_000, 60_000, 120_000
    V3_STEPS = 40_000
    LOOKAHEAD_GRID = LOOKAHEAD_GRID[:2]
    PLATEAU_CHUNKS = 1
    GAMES_FIELD = GAMES_MIRROR = GAMES_SCRIPTED = GAMES_LOOKAHEAD = 2
    RULER_PER_DECK = 10
    SPEED_STEPS, SPEED_WARMUP = 40_000, 10_000


def mlabel(steps):
    """How a step count appears in task and file names: 005M, or 000040k for test sizes."""
    return f"{steps // 1_000_000:03d}M" if steps % 1_000_000 == 0 else f"{steps // 1000:06d}k"
