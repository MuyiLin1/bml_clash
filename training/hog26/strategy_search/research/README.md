# Hog 2.6 experiments

We want to answer three questions in order.

1. **What does the bot need to see?** Predict game outcomes from increasingly rich observations and measure the error on separate games.
2. **When should it follow the clone?** Replay a disagreement twice from the same position, changing only the first move. Train a small network to choose between the proposals.
3. **How should it search?** Freeze that network. Give each optimizer the same number of games to find strategy settings. Evaluate selected settings against a different opponent with fresh battle seeds.

[Read the pseudocode](ALGORITHMS.md) for the equations and the order of operations. [Return to the NumPy baseline](../README.md) for the original two-parameter experiment.

## Quick start

All commands run from **training/hog26/strategy_search**. Use Python 3.12 on a platform with a compatible RoyaleSim wheel. The scripted experiment needs no GPU, phone, replay download, or pretrained weights.

```bash
cd training/hog26/strategy_search
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-research.txt
python -m unittest discover -s tests -v
python -m unittest discover -s research/tests -v
python -m research train --games 2 --branches 2 --repeats 1 \
  --mirror --backward --matrix --out experiments/first
python -m research compare --model experiments/first/models.pt \
  --methods random flow-gd --batch 2 --budget 4 --out experiments/comparison
```

Each run needs a new output directory. The commands create it. If a run fails, choose a different name for the retry. Set aside time for the simulator. The comparison above runs 128 complete games on four decks. Training also restores snapshots and plays partial games. The code runs serially on CPU and retains snapshots in memory, so increase games gradually.

The default scripts are push (actor), patient (clone), defend (training opponent) and patient (evaluation opponent). The clone here is a placeholder. Push and patient often disagree only about waiting. Try `--actor random --clone patient` or `--actor push --clone defend` for different decision distributions. Pass the same actor and clone when reloading a model. The four built-in example decks come from [arena.py](arena.py).

## Using the team's checkpoints

Use an environment with the team's versions and model artifacts. Confirm the path of the actual checkpoint you want to evaluate. From the same directory in Bash or Zsh, share the following flags across runs.

```bash
players=(
  --actor ../runs/v2/runs/XS-batch-s2/at/040M
  --clone ../runs/clone_1000
  --field ../runs/field/clone
  --ruler ../runs/v2/ruler
  --decks ../runs/field/decks.json
)
python -m research train "${players[@]}" --games 24 --branches 4 --repeats 3 \
  --backward --rounds 4 --out experiments/hog
python -m research compare "${players[@]}" --model experiments/hog/models.pt \
  --methods random ecp ecp-gd flow flow-gd flow-noise ecp-flow-gd \
  --budget 16 --batch 2 --dim 16 --pairs 2 --test-pairs 10 --out experiments/hog-search
```

That comparison costs **7,536 games**. The models and decks are external to Git. Each player accepts a RoyaleGym script name or a RoyaleLearn checkpoint directory. For custom decks supply a JSON document matching the team's format, e.g. `{"field":[{"archetype":"cycle","deck":["HogRider","Musketeer","Cannon","IceGolemite","IceSpirits","Skeletons","Fireball","Log"]}]}`. Use unique archetype names. Only the standard 2,305 actions and default observation layout are supported. Run the reference evaluation separately before interpreting scores if package versions or decks change.

## Is the selector itself helping?

Use the same four player paths, deck file and seed as training. The selector-only comparison skips optimization. Use the actor path that actually supplied the training games. For the December pilot this was `../runs/v3/runs/S-batch8k-s0/at/075M`.

```bash
python -m research compare "${players[@]}" --model experiments/hog/models.pt \
  --selector-only --test-pairs 2 --seed 42 --out experiments/hog-selector
```

Read three rows in report.json. Actor always follows the original policy. Untrained flips a fair coin on disagreements. Trained uses the learned selector at the same starting probabilities. Compare trained minus untrained to isolate the effect of training. Compare trained minus actor to check whether the complete intervention beats the original. Same outcomes on the two controls in a few games do not imply the policies agree.

This costs 3 × 2 × decks × test pairs, or 144 games on the twelve-deck panel with two pairs. The default delta and interval columns use the actor as the reference. Two seeds are too few for reliable uncertainty estimates. Keep the test results separate from optimizer selection.

## File guide

| File | Responsibility |
|---|---|
| [__main__.py](__main__.py) | Command line, training order, held-out comparison and artifact files |
| [arena.py](arena.py) | Simulate Hog games from both sides, load checkpoints, capture and restore positions |
| [features.py](features.py) | Encode observed state, decode action IDs, classify disagreements and reflect the board |
| [actions.py](actions.py) | Train a masked timing → slot → tile imitation model and check shortlist coverage |
| [learning.py](learning.py) | Value prediction, bootstrap critics, selector, adaptive KL, clipped and natural updates |
| [curriculum.py](curriculum.py) | Backward segments, deck vectors, opponent selection and paired learning progress |
| [optimization/flow.py](optimization/flow.py) | Neural velocity field, weighted fitting, ODE sampling and expansion |
| [optimization/search.py](optimization/search.py) | Equal budgets, filtering, gradient refinement and plateau detection |
| [diagnostics.py](diagnostics.py) | Matrix games, paired intervals and a standalone Hungarian matching helper |
| [tests](tests/test_research.py) | Simulator and numerical regression tests |

Optimization lives in its own package. It requires only a callable that returns one score per seed block. You can compare optimizers on a cheap function before running a game.

```python
import numpy as np
from research.optimization.search import search

def score(z):
    value = np.exp(-10 * ((z[0] - .2)**2 + (z[1] - .8)**2))
    return np.array([value])

trials = search(score, "flow-gd", seed=42, budget=24, max_dim=4)
print(max(trials, key=lambda trial: trial.score))
```

## Training options and results

`--seed` defaults to 42. It controls the proposal stream, Torch and battle panels. Use the same value for paired comparisons. Repeat the entire experiment with several seeds and checkpoints before drawing conclusions.

| Training flag | Default | Meaning |
|---|---:|---|
| --games | 4 | Source matches plus the same number of separate validation matches |
| --branches | 2 | Maximum sampled disagreements per source game |
| --repeats | 2 | Paired continuations per disagreement and per local matrix cell |
| --rounds | 1 | Full-game practice updates after branch training. Zero skips practice |
| --explore | 0.5 | Critic disagreement bonus in practice. Zero disables the entire critic tilt |
| --natural | off | Replace clipped updates with damped natural policy steps on the selector |
| --mirror | off | Add mirrored examples to preference training. Treat symmetry as an approximation |
| --backward | off | Rehearse 30-second segments in reverse, including overtime when present |
| --matrix | off | Solve one simulated two-action, two-reply zero-sum subgame if available |

Read **report.json** first. Each feature row gives cumulative input width and held-out binary cross-entropy. Lower is better. Results are averaged equally over matches with disagreements. The scripts report the ablation and use all features in the selector. Reserve independent games for final model selection.

- **examples** ranks paired disagreements by absolute mean outcome gap. Positive clone_gain favors the clone. Inspect moves, clock, kind and paired scores before treating an example as a coaching puzzle.
- **imitation** reports negative log likelihood for timing on all decisions, then slot and placement conditional on a play. Top-ten coverage asks how often a per-card tile shortlist from training would preserve the validation action.
- **segments** lists start seconds, game counts and mean targets from end to beginning. **practice** records sampled decks and paired before/after gains.
- **interpolation_bce** evaluates 11 points between initial and trained selector weights on noisy preferences from held-out games. A win labels the selected move, a loss labels its alternative, a draw labels both equally. This is a diagnostic, not counterfactual ground truth.
- **local_game** gives both action lists, the payoff matrix, our maximin mixture and its value. It can be null if no eligible decision exists. Its two replies are illustrative.
- **models.pt** stores the selector, factored imitation model, four critics, input width, card order and actor/clone names. Compare reloads the selector only. The factored model is a separate supervised experiment. The optimizer never changes the two original policies.

## Compare options and results

| Search flag | Default | Meaning |
|---|---:|---|
| --model | absent | Without a model, use the original gate plus the additional signed controls |
| --methods | random flow-gd | One or more methods from the list below |
| --budget | 8 | Candidate strategies per method, including initial exploration |
| --batch | 2 | Candidates per round. Use at least two rounds to learn |
| --dim | 8 | Maximum permitted size from 2, 4, 8 or 16. All runs start at 2 |
| --patience | 2 | Stale rounds before doubling the size. Improvement threshold is one score point |
| --pairs | 1 | Seeds per deck in search, played from both sides |
| --test-pairs | 2 | Fresh final seeds per deck, also played from both sides |

Methods are uniform random search (`random`), slope filtering (`ecp`), filtered surrogate refinement (`ecp-gd`), neural flow sampling (`flow`), flow with strategy refinement (`flow-gd`), flow with noise-space refinement (`flow-noise`) and flow with refinement then filtering (`ecp-flow-gd`). The analytical flow and exact mixture control remain in the [original experiment](../README.md).

Cost in games is 2 × deck count × (methods × budget × pairs + (methods + 2) × test pairs). Search history records each strategy, score, approximate interval radius and source. Vector length shows when expansion happened. The final panel includes the original actor and the fixed [0.5, 0.5] setting, which includes the trained selector if loaded. A zero strategy with a trained residual is not an actor baseline.

Inspect **test** first. Outcomes have shape [seed, deck, seat]. A win earns 1, a draw 0.5 and a loss 0. Delta is the score difference from the unmodified actor. Multiply by 100 for percentage points. Interval is a paired seed-block bootstrap interval or null with one block. Tiny panels can produce zero-width intervals by chance. No method sees final results during selection. Keep further opponents in reserve for confirmation.

## Scope and limitations

- Data comes from simulation with the selected policies. Loading a pro clone does not import raw human replays. The board representation pools spatial channels. It does not recover each troop's exact speed, range, attack timer or target. Full opponent decks inform the curriculum only. Policy features use the observation's inferred memory.
- This is a selector over two sampled legal actions. If both policies miss a move, the selector cannot invent it. It uses terminal or segment outcomes and a clipped surrogate, not the team's full PPO/GAE training loop. The KL term is over two choices, not all tile logits.
- Snapshot branches are offline diagnostics. Never pass a full snapshot or the opponent's legal mask to the player. Mirroring can change pathfinding or tie breaking. The association helper is independent of live ClashVision.
- ECP filtering is heuristic with uncertain observations. With one search pair its radius is one, effectively disabling pruning. Increase pairs and check repeated results before interpreting the filter. Gradients come from a surrogate. The simulator verifies selected proposals.
- A saved model is specific to the card vocabulary, feature layout and source policies. Changing checkpoint contents in place or changing a patch requires a fresh study. Neither the search history nor the simulator snapshots are a resumable training checkpoint.
