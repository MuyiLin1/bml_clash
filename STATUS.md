# Setup status (Phase 0 on `bruinml`)

Log of the steps in `CLAUDE_CODE_SETUP.md`. Newest step at the bottom.

## Step 1: SSH connection (2026-11-18)
- `ssh -o BatchMode=yes bruinml 'echo ok'` printed `ok`. Non-interactive SSH works.

## Step 2: Inventory (2026-11-18)
| Item | Value |
|---|---|
| Hostname | `ming-chang-ThinkStation-P3-Tower-Gen-2` (single workstation, not a cluster) |
| CPUs (`nproc`) | 24 |
| RAM | 45 GB total, 42 GB available; swap 7 GB |
| GPU | 1x NVIDIA RTX 4000 Ada, 20 GB (1.4 GB already used by another user's `python` process), driver 595.99.02, CUDA 13.2 |
| Disk (`df -h ~`) | `/` 1.9 TB, 1.1 TB free (home is on `/`) |
| `sbatch` | not found: no SLURM, so long jobs go in `tmux` |
| `java` | not found (step 7 installs it in home) |
| `conda` | not found |
| `uv` | not found |
| `python3` | `/usr/bin/python3`, Python 3.14.4 |

No STOP condition: there is a GPU and well over 50 GB free in home.

Watch-outs:
- Python 3.14 is very new; some pinned packages (e.g. in `ClashAI/requirements.txt`) may lack 3.14 wheels.
  If so, install a user-level Python 3.11/3.12 (e.g. via `uv`, installed in `~`).
- The GPU is shared: someone else has a process on it.

## Step 3: Repo on the cluster (2026-11-18), BLOCKED on push
- Committed locally: `CLAUDE.md`, `CLAUDE_CODE_SETUP.md`, `clash-bot/` (28 files). `glp-design-workflow/` left out.
  `clash-bot/.gitignore` already excludes `data/`, `runs/`, `logs/`, `.venv/`, `.env`; no secrets or large files found.
- `git push origin main` failed: `Permission to MuyiLin1/bml_clash.git denied to muyi-lin_hpeprod` (403).
  The only GitHub login on this Mac (keychain, `gh`, and SSH key) is the work account `muyi-lin_hpeprod`.
- The repo is public: `git ls-remote` from the cluster works and shows the old HEAD `3b4891e`.
- Created `~/clash_data` and `~/clash_runs` on the cluster (home is `/home/bruinml`).
- Not yet done: clone to `~/bml_clash` on the cluster (waiting for the push).

## Manual setup on `bruinml` (2026-11-22, Muyi)
- Code copied with `rsync` from the Mac to `~/bml_clash` (GitHub push still blocked; upload later).
- Python 3.12 via `uv` (system Python 3.14 is too new); venv at `~/bml_clash/ClashAI/.venv`;
  `uv pip install -r requirements.txt pytest` (added `polars` to requirements.txt: `tools/hf_to_crawl.py` needs it).
- ClashAI expects RoyaleSim's source data at `ClashAI/research/ext/Royale/RoyaleSim/data`. Fix: symlink it to the
  pip-installed package data:
  `ln -sfn "$(python -c 'import royalesim,os;print(os.path.dirname(royalesim.__file__))')/data" research/ext/Royale/RoyaleSim/data`
- Tests (`ROYALE_RUNTIME=unpinned-linux`): 46 passed, 4 skipped, 2 failed. Both failures are `tools/build_degraded.py`,
  which is missing from the ClashAI snapshot (not needed yet). RoyaleSim 0.1.53 reproduces ClashAI's recorded public trace.
- Not yet: `habit_terms.py` needs `cards-160402017-20261006.json`, not in the pip package.

## Pro replays and Hog 2.6 data (2026-11-23)
- Machine downloads from Hugging Face at ~30 KB/s, the Mac at ~3 MB/s. Downloaded on the Mac with `curl` (Mac Python
  fails certificate checks on the work network), copied with `rsync`, verified on the machine: `DONE ok 52 bad 0`.
- Main deck is now Hog 2.6: `ClashAI/pipeline/decks/hog26.yaml`.
- BUG FIXED in `ClashAI/tools/hf_to_crawl.py`: `base()` stripped evolved forms (`-ev1`) but not hero forms (`-hero`), so
  decks with Hero Musketeer / Hero Ice Golem never matched. Before: 268 Hog 2.6 matches. After: 14,040 matches
  (14,305 deck-sides, the same number as ClashAI's own census), 12,492 of them Path of Legends (Ranked).
- Missing from the ClashAI snapshot: `icebow/config/config.yaml` and `hogeq/config/config.yaml` (screen-to-tile
  calibration, needed for the CV step), `tools/build_degraded.py`, all `icebow/data/` (checkpoints, crawls).

## Training route changed (2026-11-23)
- ClashAI's snapshot cannot train on its own: the step that replays pro matches through the engine
  (crawl -> `corpus_v3`), the deck `config.yaml` files and every starting checkpoint are missing.
- RoyaleGym's makers publish the whole route as pip packages (`royalegym[all]`): `royaleimitate.from_replays`
  replays IL_Replay matches in the engine (handles `-ev1`/`-hero`), `clone` trains a copy, and RoyaleLearn's
  `Learner(opponent="self", extensions={"warm_start": ...})` continues with PPO self-play.
- New folder `training/hog26/`: `step1_clone.py`, `step2_test.py`, `step3_selfplay.py`. Own venv, Python 3.12.
  Reads the replays we already downloaded (`ClashAI/data/hf`), so no slow download on the machine.
- ClashAI stays as a reference (and its observation code for the CV step).
