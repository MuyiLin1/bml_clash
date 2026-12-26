# Fine-tuning the V3 policy itself

For full-network PPO, a smaller student, PCA and matched evaluation, use the [GPU guide](GPU.md). This page describes the separate head-only control.

Run these scripts from `training/hog26/strategy_search` using Python 3.12 and the packages in `requirements-research.txt`. Keep all player files out of Git.

This experiment starts with the actual weights of Muyi's S-batch8k-s0 export. Its shared board encoder and matching value head stay fixed. Each update changes weights in the pointer policy head. The exported player consumes the original observation and chooses its own legal action. It needs no clone, selector, flow or extra network at play time.

## Reproduce a small run

The checkpoint labeled 000060004320 on the workstation has the same actor digest as the **075M export**. Checkpoint step labels alone are ambiguous. The loader rejects mismatched actor weights before using the critic. If a checkpoint has rotated away, locate another exact match before continuing.

```bash
source ../.venv/bin/activate
python -m unittest continuation.test_continuation -v
base=../runs/v3/runs/S-batch8k-s0
actor=$base/at/075M
pair=$base/checkpoints/000060004320/actor_critic
demos=../runs/demos_1000/9d999277bc76d228
out=experiments/v3-head-01
device=cpu
for arm in ppo guided random flow; do
  python -m continuation --actor "$actor" --pair "$pair" --demos "$demos" \
    --method "$arm" --device "$device" --updates 8 --games 4 --horizon 32 \
    --seed 712 --budget 8 --examples 128 --out "$out/$arm" || break
done
python -m continuation.evaluate --decks ../runs/field/decks.json --ruler ../runs/v2/ruler \
  --device "$device" --pairs 1 --seed 3500421 --out "$out/heldout.jsonl" \
  "$actor" "$out/flow/candidate" "$out/random/candidate" "$out/ppo/candidate" "$out/guided/candidate"
```

Each run creates a fresh output folder. The replay path must contain manifest.json and at least one part-*.npz from the base Hog demonstrations. The local pilot had only part-00000.npz and used RoyaleGym 0.1.30, RoyaleSim 0.1.53, RoyaleLearn 0.5.26 and Torch 2.16. Using all shards changes the demonstration sample. Rebaseline on the same software stack and seed panel whenever package versions change.

On the shared machine check utilization first, use the project environment in tmux and select `device=cuda` when capacity is available. CPU is the default. Memory grows with games × horizon because the code caches board features on the selected device. This implementation is intended for small experiments. Do not scale directly to millions of decisions without measuring throughput, checkpoint frequency and working memory.

## Pseudocode and responsibilities

**[model.py](model.py)** loads the original actor and matched critic. It reconstructs the legal mask and spatial planes of the replay format. The input vectors contain the visible portion of the deck. We require all eight Hog cards to be known and give each sampled wait/play group equal weight if both occur. This favors later positions. A Hog player in the replay pool need not be the tracked professional.

**[rollout.py](rollout.py)** runs both seats with the current V3 actor. The games persist across update boundaries. Each seat supplies a training example at every decision. Four games × two seats × 32 decisions × eight updates gives 2,048 seat decisions. With 500 ms per decision each update sees 16 seconds per game. Shorter updates give earlier feedback but can also increase optimizer overhead.

```text
freeze the policy for one window
for each tick in the window:
    encode the public board for both seats
    sample legal actions and store their distributions
    advance the simulator with RoyaleLearn potential rewards
    reset only games that truly ended
bootstrap unfinished games using the matched V3 critic
work backwards with discount 0.999 and GAE lambda 0.95
discard future credit at true game ends
```

**[optimize.py](optimize.py)** uses alternating games for gradient fitting and proposal screening. Both seats of each match stay together. The screen is internal training data. The separate ruler sees no candidates until evaluation.

```text
g = unit gradient of the clipped policy objective at the old head
h = unit gradient of the replay action log likelihood
start with the old head, worth zero estimated improvement
for each proposed coefficient pair (a, b):
    test old weights + radius × (a g + b h)
    reject excess mean KL on either split
    score = clipped surrogate change on screening games minus larger mean KL
keep the highest positive score or leave the weights untouched
```

The ppo arm uses one normalized gradient proposal. It is a control for this head-only experiment, not a reproduction of the team's full PPO trainer. Guided also tries (1, 0.25). Random and flow both try eight proposals by default, including the pure self-play step. Their first four proposals match. Flow fits a small velocity field to the coefficients weighted by standardized screening scores and integrates it for the remaining four. The optimizer can change both timing and placement through the original head. It does not optimize a mixture of sampled actions.

**[__main__.py](__main__.py)** logs the coefficients, candidate scores and KL, direction cosine, elapsed times and number of replay plays. The default maximum mean KL is 0.005 and the radius is 0.01. The loader checks the exported candidate can be read by RoyaleLearn. Keep the source unchanged. Only promote after a separate game evaluation.

**[evaluate.py](evaluate.py)** plays both seats against the fixed ruler on each field deck. It pairs random draws across policies by deck, role and step. Score wins as one and draws as half. Use multiple seeds and report paired differences. A positive surrogate score does not guarantee better play.

## What would establish speed or strength?

- For horizon tests, keep total decisions fixed. For example, change 32 × 8 to 128 × 2. The number of updates and replay samples also changes. Report both costs alongside the final scores.
- For flow, use random as the matched proposal-budget control. Measure time to the same evaluation score over repeated training seeds. A flow can cost more than random search in only two dimensions.
- For imitation, compare guided and pure self-play and inspect the gradient cosine. Positive agreement does not establish that the demonstration improves a particular decision.
- This tests short-window mirror self-play with a fixed critic. Different training decks, actor-critic co-training, and backward training from endgame snapshots require separate experiments. Avoid interpreting one small panel as evidence about the full training pipeline.

### Isolate optimizer cost

Run this after setting the variables above. It caches one self-play window and one demonstration sample, restores the same starting weights before each search, warms up both methods once and alternates order across the six timed repetitions. CUDA timing synchronizes the device. These are repeated measurements of one window, not independent training runs.

```bash
python -m continuation.benchmark --actor "$actor" --pair "$pair" --demos "$demos" \
  --device "$device" --out "$out/timing.jsonl"
```

For the long-window comparison run the same training command with `--method guided --horizon 128 --updates 2` and a fresh output directory. That arm uses the same 2,048 decisions as the shorter guided run, with two proposal screens instead of eight. The short and long arms include 1,024 and 256 sampled demonstration rows respectively.
