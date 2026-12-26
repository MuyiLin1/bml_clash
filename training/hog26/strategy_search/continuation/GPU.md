# Can we beat V3 with the same GPU budget?

The [project page](../../../../docs/clash.html) explains the policies, the [selector pilot](../research/v3-pilot/README.md) and the [head-only pilot](pilot/README.md). Neither pilot demonstrated an improvement. This experiment updates the full shared network. Keep the original as the first evaluation entry. No script promotes a candidate.

## Prepare the workstation

Run from the repo root on the allocated GPU machine. Use the team's Python 3.12 environment with a CUDA-enabled PyTorch build compatible with the driver. If creating a fresh environment, install that build first, then install the remaining dependencies. Check the allocated device and available memory before starting. Use tmux for long runs.

```bash
cd training/hog26/strategy_search
source ../.venv/bin/activate
python -m pip install -r requirements-research.txt
python -m unittest continuation.test_train continuation.test_continuation -v
nvidia-smi
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
```

Tests create tiny random networks, run real RoyaleGym battles on CPU and reload the saved weights. They need no team data. The GPU launcher needs these existing files outside Git. Paths are relative to strategy_search.

| Input | Default under ../runs | Contents |
|---|---|---|
| ACTOR | v3/runs/S-batch8k-s0/at/075M | policy.json, environment.json and actor.safetensors |
| PAIR | v3/runs/S-batch8k-s0/checkpoints/000060004320/actor_critic | matching actor.safetensors and critic.safetensors |
| Fixed ruler | v2/ruler | policy.json and actor.safetensors |
| Deck list | field/decks.json | field array of 12 unique archetypes and decks |

Set RUNS to an absolute directory to relocate the tree. ACTOR and PAIR override just those two directories. The loader checks the two actors have identical SHA-256 hashes. A checkpoint number alone cannot establish this match. If the original pair rotated away, locate its archived copy. Use the shared-trunk float32 configuration, original observation layout and base Hog deck. Replay data is only needed for the [separate guided experiments](README.md).

## Launch

Use a fresh output path each time. The first line is a wiring check. Even this runs 96 full evaluation games on a 12-deck panel. The second is a starting experiment. Tune the budgets using measured throughput.

```bash
GAMES=2 HORIZON=32 BATCH=16 UPDATES=1 DISTILL=1 PAIRS=1 EVAL_SEED=6000000 bash continuation/gpu.sh experiments/smoke
SEED=712 PAIRS=2 EVAL_SEED=6100000 bash continuation/gpu.sh experiments/run-712
```

The launcher checks required files and CUDA, trains sequentially on one visible GPU and stops on failure. Use CUDA_VISIBLE_DEVICES if the scheduler has not already set it. By default, 8 games × 2 seats × 32 decisions × 64 updates gives 32,768 seat decisions for each PPO arm. The student also uses 128 teacher windows, another 65,536 decisions. Two evaluation seeds × 12 decks × two seats give 48 games per actor. The student pays extra training cost. Compare both PPO-only and total time. A short run can leave the student far below V3.

## What updates the parameters?

[train.py](train.py) uses [rollout.py](rollout.py) to play both sides of Hog mirror battles. The simulator runs on CPU. Batched networks and training run on the selected device. Memory grows with GAMES × HORIZON for stored observations and probabilities. Reduce BATCH first for gradient memory, then reduce GAMES if needed. The full trainer recomputes differentiable features instead of retaining a frozen feature cache.

```text
direct arm
    load the original weights and enable gradients on encoder, policy and critic
student arm
    initialize a 64-channel, three-block player
    for each teacher window
        play V3 against itself and record its legal probabilities and values
        fit the student to KL(teacher || student) + 0.5 × value MSE
    save the student and start fresh battles and a fresh optimizer
both arms
    collect both seats with the current player under no_grad
    keep unfinished games alive and bootstrap their values
    compute GAE with gamma 0.999 and lambda 0.95
    freeze the returns and normalize advantages across the window
    shuffle twice and recompute policy and value on each minibatch
    minimize negative clipped PPO objective + 0.5 × return MSE
    clip gradient norm to 0.5 and take an Adam step
    export periodically and validate the final player
```

PPO uses a 0.2 ratio clip, learning rate 1e-5 and no entropy bonus. Distillation uses 3e-4. The small model learns from V3 rather than human labels. Forced waits contribute to the value objective and have zero policy gradient. Monitor choice_rows. The head-only flow and replay experiments are independent controls.

## Inspect, continue and compare

Each arm records run.json with input hashes, device, settings and parameter count. Per-window JSONL records losses, mean minibatch KL before each step, seat decisions, seconds and peak allocated GPU bytes. These times exclude startup, export and evaluation. Measure elapsed job time separately. Checkpoints every 16 windows and at phase ends contain actor, critic and metadata. To continue from weights after interruption, pass the same checkpoint as both actor and pair. This starts fresh games and Adam state. It is not a bit-for-bit resume.

```bash
saved=experiments/run-712/direct/ppo-64
python -m continuation.train --device cuda --actor "$saved" --pair "$saved" \
  --seed 90000 --updates 128 --out experiments/continued
python -m continuation.compare experiments/run-712/games.jsonl
```

[evaluate.py](evaluate.py) plays the ruler against original V3, direct PPO, distilled student and student after PPO. [compare.py](compare.py) matches deck, seat and seed, rejects incomplete panels and writes score percentages, percentage-point changes and counts of better and worse outcomes to comparison.json via the launcher. Draws score half. These are comparisons against a common opponent. Repeat across training seeds, use new evaluation seeds for confirmation, and test other opponents before replacing V3. Keep tuning games separate from the final report. Inspect losses by deck and seat even if the aggregate rises.

## Optional feature diagnostic

```bash
base=../runs/v3/runs/S-batch8k-s0
python -m continuation.pca --device cuda --actor "$base/at/075M" \
  --pair "$base/checkpoints/000060004320/actor_critic" --out experiments/run-712/pca.json
```

[pca.py](pca.py) accumulates channel covariance across tiles in alternating games. It reconstructs final features on the other games and reruns the unchanged head. Retained energy is relative to the training mean. KL and changed top actions exclude forced waits. Full rank should give near-zero KL. This measures sensitivity, not a smaller inference graph. Repeat with other seeds and longer horizons before choosing a width. Use --channels 32 --blocks 2 with --distill 128 in continuation.train to test a smaller model. Set --updates 0 for distillation alone.
