# clash-bot

Code for the Clash Royale bot project. Right now it holds William's simulator (`clashsim/`) and the
first pipeline step: downloading the IL_Replay pro-replay dataset and checking the simulator against
it ("simulator verification", priority #1 in the plan).

| Path | What it is |
| :--- | :--- |
| `clashsim/` | The Python simulator (see `clashsim/README.md`). `Game.play(..., enforce=False)` places a card without hand, elixir or tile checks, for re-driving recorded matches. |
| [audit/](audit/PHYSICS_AUDIT.md) | Run `python audit/physics_audit.py` from `clash-bot` to compare the simulator with the bundled replay sample. The report separates natural match endings from continued diagnostic playback. |
| `viewer/` | `index.html` replays simulator logs; `arena_test_bench.html` is the drag-and-drop sandbox. Both open directly in a browser. |
| `pipeline/download.py` | Downloads VanguardX101/IL_Replay (about 1.9 GB of Parquet). |
| `pipeline/coverage.py` | Indexes every match and reports which cards clashsim is missing, ranked by how many matches each one unlocks. |
| `pipeline/drive.py`, `pipeline/verify.py` | Re-drive recorded matches in clashsim, in parallel, and score agreement with the real results. |
| `setup/` | SSH config example, one-shot cluster setup, SLURM template. |
| `tests/` | Simulator mechanic tests, and an end-to-end pipeline test on a fake dataset that clashsim generates itself. |

## 1. Connect VS Code to the cluster

1. Install the **Remote - SSH** extension in VS Code.
2. Copy the right block from `setup/ssh_config.example` into `~/.ssh/config` on your laptop and fill
   in the hostnames. If you have no key on the cluster yet: `ssh-keygen -t ed25519`, then
   `ssh-copy-id clash-gpu`.
3. Check it works in a terminal first: `ssh clash-gpu`. Then in VS Code: Command Palette →
   *Remote-SSH: Connect to Host…* → `clash-gpu`, and open the repo folder on the cluster.

## 2. Set up on the cluster (once)

```bash
git clone <our repo url> clash-bot && cd clash-bot
bash setup/remote_setup.sh          # venv + packages + all tests + reports CPUs/GPUs/SLURM
source .venv/bin/activate
export DATA_ROOT=/somewhere/with/space/il_replay     # put this in ~/.bashrc
python -m pipeline.download --root $DATA_ROOT        # on the login node if compute nodes are offline
```

## 3. First real run: how good is the simulator?

```bash
python -m pipeline.coverage --root $DATA_ROOT --out runs/coverage
python -m pipeline.verify  --root $DATA_ROOT --replays runs/coverage/supported_replays.parquet \
       --out runs/verify_001 --limit 2000 --record 10
```

Long runs: `sbatch setup/job.slurm <command>` if the cluster has SLURM, otherwise run inside `tmux`.
This step is CPU work; a match takes about 0.3–0.5 s on one core.

**Check these first**, because they rest on guesses about files we have not opened yet:

- `runs/coverage/summary.json` → `decks_not_parsed` should be close to 0. If it is not, print one
  `payload_json` and adjust `parse_decks` in `pipeline/replays.py`.
- `runs/verify_001/summary.json` → `low_orientation_confidence` should be close to 0 (it counts matches
  where we could not tell which player is at the bottom).
- Card levels come from the decks (median per player); tower level defaults to the lower of the two
  (`--tower-level`). Both are assumptions to confirm.

**Reading the results**

- `unlock_order.csv` is the engine to-do list: implement cards in that order. Expect `fully_supported`
  to be small at first: clashsim has 92 cards from October 2023 data, two spells (Fireball and The
  Log), and no evolutions, heroes or champion abilities. `--evo-as-base` treats evolved cards as their
  base card to get more matches in early, at the cost of accuracy.
- `result_agreement` only means something next to `majority_baseline` (always guessing the more common
  result). Crown agreement is the stricter check.
- `plays_with_elixir_deficit` counts real plays the simulator thinks could not be afforded; it points
  at timing or elixir errors. `plays_on_illegal_tiles` points at deploy-rule errors (pocket depth).
- Re-driving is open-loop: recorded plays are replayed whatever the simulator does, so one early
  divergence spoils the rest of a match. Use the saved logs in `runs/verify_001/logs/` (drag into
  `viewer/index.html`) next to the real replay to see where it goes wrong.

## 4. Working together

One branch per task, small pull requests, and never commit `data/`, `runs/` or credentials (they are
in `.gitignore`). Run `python tests/test_engine.py && python tests/test_pipeline.py` before pushing.
