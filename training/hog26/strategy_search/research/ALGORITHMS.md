# Pseudocode for the experiments

[Setup and command reference](README.md) · [Entry point](__main__.py)

The **actor** and **clone** are frozen players. The **selector** is the small network trained here. The **strategy** z is a list of numbers held fixed for a whole battle. The **optimizer** is a separate program that chooses which z to test next.

## 1. Observe and choose

See [features.py](features.py) and [arena.py](arena.py). A tile play is 1 + 576 × slot + 18 × y + x. Zero means wait. RoyaleGym presents each player in their own frame. Horizontal reflection changes x to 17 − x.

```text
for each decision:
    ask both players for a legal move on the same public observation
    if they agree, execute the move
    otherwise:
        classify as timing if exactly one move waits
        classify as card if the slots differ
        classify as tile otherwise

        x = global numbers plus pooled board counts, health and statuses
        append estimated enemy resources, possible hand and card mechanics
        append pressure, disagreement type and both proposed moves
        base = z[1] for timing, z[2] for all other disagreements   (one-based)
        adjustment = learned_selector(x) + dot(extra coordinates, controls) / 4
        p = clamp(base + adjustment, 0, 1)
        with probability p play the clone's move, otherwise play the actor's
```

The selector residual is sigmoid(network output) − 0.5. It starts at zero. Feature ablation predicts the eventual game outcome using state features only, before adding either proposed action.

| Coordinates, one-based | What they multiply |
|---|---|
| 1–2 | Base clone probabilities between 0 and 1 |
| 3–4 | Estimated elixir advantage and mean tower HP lead |
| 5–8 | Timing, card and tile indicators, then hostile presence on our half |
| 9–12 | Net board pressure, elapsed regulation fraction, own elixir and proposed cost difference |
| 13–16 | Placement depth difference, pressure asymmetry, fraction of enemy cards seen and possible seen cards |

Coordinates 3 onward are signed in [−1, 1]. Controls are clipped to that range. Some controls are correlated. Additional capacity might fail to improve held-out results.

## 2. Learn from the same position twice

See [arena.py](arena.py), [learning.py](learning.py) and [actions.py](actions.py).

```text
split games using different seeds before extracting any training rows
collect reference actions and legal masks, including waits
train play/wait, slot and per-slot tile distributions on the training games
measure their log losses and shortlist coverage on the validation games

for each sampled disagreement in a training game:
    for each branch seed:
        restore the snapshot, force the actor's action, finish the game
        restore it again, force the clone's action, finish with the same policy
    delta = average(clone outcome minus actor outcome)
    train the selector toward the better proposal with weight |delta| (1 + |delta|)
    skip tied preferences by giving them weight zero
    optionally reflect lanes, proposed tiles and corresponding tower features

for each of four critics:
    resample whole source games with replacement
    fit two outputs to mean actor-branch and clone-branch outcomes
```

The two continuations use matched random streams. The opponent may react differently to the changed state. A large absolute difference identifies a sensitive decision. Its sign says which branch scored better under the specified continuation. One pair is inadequate to establish superiority.

The separate factored model produces a 32-number hidden representation. It masks illegal choices before normalizing and multiplies P(play), P(slot given play) and P(tile given slot). The selector uses both proposed actions and its own learned features. It does not call this auxiliary model.

## 3. Rehearse the endgame and choose opponents

See [curriculum.py](curriculum.py).

```text
for each 30-second boundary, latest first:
    restore every available training snapshot at that boundary
    play until terminal or the next boundary with a trained value model
    if terminal, use the outcome, otherwise use the later model at the reached state
    update the selector on the segment
    fit a value model from starting states to these targets for the previous segment

for each practice round:
    represent each deck by card membership and averaged card mechanics
    share measured progress across decks using cosine similarity
    add an under-sampling bonus and mix in 15% uniform selection
    draw a practice opponent
    measure the selector on a pair of games from opposite sides
    collect two fresh training games with exploration, then update
    remeasure the original pair and feed the difference back to the sampler
```

During practice, multiply the two prior probabilities by exp(3 × (mean Q + exploration × standard deviation)) and renormalize. Store the actual sampling probability. A positive exploration coefficient activates the entire tilt. The comparison uses the selector alone.

## 4. Update the selector

See [learning.py](learning.py). On the training batch, keep the old probabilities and advantage estimates fixed.

```text
advantage = realized target − expected value of the two proposals under the old gate
ratio = current probability of the chosen alternative / stored probability
surrogate = minimum(ratio × advantage, clip(ratio, 0.8, 1.2) × advantage)
scale = 0.05 / (1 + 5 × uncertainty + 3 × absolute critic value gap)
loss = average(scale × KL(current gate || 90% clone gate) − surrogate)
use three Adam steps, or solve a damped Fisher system for one natural step
```

The natural update uses Hessian-vector products of Bernoulli KL and up to eight conjugate-gradient iterations. The step size uses a local quadratic approximation. There is no guarantee of monotonic improvement.

## 5. Optimize the strategy with a fixed budget

See [optimization/search.py](optimization/search.py) and [optimization/flow.py](optimization/flow.py). The objective receives a vector and returns one observation per battle seed, averaged across both seats and all decks.

```text
start at dimension 2 with a common uniform batch
until the fixed candidate budget runs out:
    map old points into the current space by appending zeros
    for flow methods, refit the velocity field on past points weighted by score
    draw a pool of uniform or transported proposals
    optionally refine proposals with the gradient of the kernel predictor
    optionally retain candidates whose estimated upper bound can beat the incumbent
    fill remaining slots uniformly, reserving one exploratory slot when batch > 1
    simulate each selected point and append the measured scores to history
    after patience rounds without a one-point gain, double the dimension up to its cap
select the best observed setting from each method
evaluate all selected settings, the unmodified actor and the fixed setting on fresh seeds
```

### Learn the flow

```text
convert the first two coordinates to signed values and invert tanh away from the edges
draw destinations proportional to exp(8 × observed score), add small Gaussian jitter
draw standard Gaussian starts and interpolation times t uniformly in [0, 1]
bridge = (1 − t) × start + t × destination
minimize squared error between velocity(bridge, t) and destination − start
sample by integrating the learned velocity with 12 midpoint steps, then bound the result
```

Time t is an integration variable. It has no relation to elapsed battle time. The weighted target depends on the empirical history. The simulator supplies outcomes and never participates in backpropagation.

### Expand without forgetting

For any old z, appending zero controls leaves its behavior unchanged. To lift the flow, freeze the old velocity and append zeros to its output. Add a trainable residual with a zero-initialized last layer over the whole space. Before fitting, the unbounded transport maps (x, y) to (old_transport(x), y). After fitting, the residual can learn cross-coordinate interactions. History reuse is valid only while the policy, game rules and evaluation panel stay fixed.

### Refine and filter

The surrogate is a weighted average of observed scores with weights proportional to exp(−squared distance / 0.25). Take one step of size 0.25 and project to the domain. The noise variant backpropagates through the integrator and steps in noise coordinates instead.

For ECP, estimate a slope from previous score differences. Each observation gives an approximate upper bound of score + sampling radius + slope × distance. Use the smallest upper bound and compare it to the largest observed lower bound. This is a noisy heuristic. The code allows unfiltered trials and uses fresh games for final comparison.
