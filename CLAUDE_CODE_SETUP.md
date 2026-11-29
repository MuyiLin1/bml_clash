# Setup instructions for Claude Code

You are running on Muyi's Mac in `/Users/linmuyi/code/bml_clash`. Your job: Phase 0 of the project plan
(get everything running on the `bruinml` cluster) and prepare Phase 1 (crforge). Run cluster commands
through `ssh bruinml '<command>'`. Do steps 1-7 in order and stop at each STOP.

## Rules
- Never ask for, type, print or save a password. If `ssh` asks for one, stop and tell Muyi to run
  `ssh bruinml` in his own terminal and log in (the `~/.ssh/config` ControlMaster setting then lets you reuse it).
- Anything longer than about 2 minutes on the cluster runs in tmux:
  `ssh bruinml "tmux new -d -s <name> '<command> > ~/clash_runs/<name>.log 2>&1'"`, then check the log.
- Ask Muyi before: installing anything outside `~` on the cluster, deleting files, downloading the
  game's data files for crforge, or touching `cr-memory-reader/`.
- After each step, add what happened (commands, numbers, errors) to `STATUS.md` at the repo root and commit it.

## Steps
1. **Check the SSH connection.** `ssh -o BatchMode=yes bruinml 'echo ok'` must print `ok`. If not, STOP
   and ask Muyi to log in with `ssh bruinml` in his terminal (see `clash-bot/setup/ssh_config.example`).
2. **Inventory.** `ssh bruinml 'hostname; nproc; free -g; nvidia-smi; df -h ~; which sbatch java conda uv python3; python3 --version'`.
   Write the answers in `STATUS.md`. STOP if there is no GPU or under 50 GB free in home, and ask where to put data.
3. **Repo on the cluster.** Commit and push the local repo (`CLAUDE.md`, `CLAUDE_CODE_SETUP.md`, `clash-bot/`;
   not `glp-design-workflow/` unless Muyi says so), then
   `ssh bruinml 'git clone https://github.com/MuyiLin1/bml_clash ~/bml_clash'` (or `git pull` if it exists).
   Create `~/clash_data` and `~/clash_runs` on the cluster.
4. **Our simulator and pipeline.** `ssh bruinml 'cd ~/bml_clash/clash-bot && bash setup/remote_setup.sh'`.
   Done when the engine and pipeline tests print `ok`.
5. **Dataset.** In tmux on the cluster:
   `cd ~/bml_clash/clash-bot && source .venv/bin/activate && python -m pipeline.download --root ~/clash_data/il_replay`,
   then `python -m pipeline.coverage --root ~/clash_data/il_replay --out ~/clash_runs/coverage`.
   Put `summary.json` and the top 20 rows of `unlock_order.csv` in `STATUS.md`.
6. **ClashAI smoke run.** On the cluster, a separate venv in `~/bml_clash/ClashAI`:
   `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`, then
   `ROYALE_RUNTIME=unpinned-linux .venv/bin/python -m pipeline.rl_royale --config pipeline/rl_royale.yaml --run smoke --smoke`.
   Its README says this is untested on a clean install: fix small breakages, and write down anything that needs
   files the repo lacks (checkpoints, replay pool). Done when the smoke run finishes or the blocker is written down.
7. **crforge prep.** Install Java 21 in home (`conda install -c conda-forge openjdk=21`, or a tarball under `~/opt`),
   clone `https://github.com/voonhous/crforge` to `~/crforge`, run `./gradlew build` without game tables.
   STOP before any `-Pcrforge.assetSource=cdn` command: downloading the game files needs a team decision.

When finished, summarise `STATUS.md` for Muyi.
