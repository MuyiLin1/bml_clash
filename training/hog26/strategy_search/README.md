# Hog 2.6 experiments

Choose a starting point.

- **[Run full PPO and policy distillation](continuation/GPU.md)** from the matched V3 weights. The [project page](../../../docs/clash.html) explains the research questions and evidence.
- **[Fine-tune the actual V3 policy](continuation/README.md)** with short self-play windows, replay gradients and flow search. See [the paired pilot](continuation/pilot/README.md) for the results.

- **[Research experiments](research/README.md)** run RoyaleSim games, build features, replay alternative moves, train small networks, and compare optimizers in 2 to 16 dimensions. See the [pseudocode](research/ALGORITHMS.md) for the main loops.
- **The original two-parameter baseline** below runs with NumPy alone in demo mode. Its analytical flow and direct sampler provide a sanity check before training the neural flow.

The entry points have separate dependencies and reports. Existing checkpoints are read only.

## Original baseline

This experiment compares a frozen reinforcement learning bot (the **actor**) with policies that sometimes choose a move from a frozen imitation bot (the **clone**). The clone learned from replays. Neither model changes its weights here.

The first question is whether following the clone helps more with timing or with choosing a play. The second is how efficiently different search methods can find a good pair of probabilities. A better mixture can improve play even when the optimizer contributes nothing.

## Run the demo first

From the repository root, use Python 3.10 or newer and NumPy. The existing Hog training environment also works.

```bash
cd training/hog26/strategy_search
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python strategy_search.py > demo.jsonl
tail -5 demo.jsonl
python -m unittest discover -s tests -v
```

The demo runs on a CPU without checkpoints or RoyaleGym. It uses a made-up landscape with two promising regions. Each strategy determines the success probability for 96 coin flips. Every method sees the same random draws during search and a fresh set for testing. All demo scores are synthetic. The pair-count flags only affect the simulator.

To get a small summary of either demo or simulator results, change the filename below as needed.

```bash
python - <<'PY'
import json
with open("demo.jsonl") as source:
    for line in source:
        row = json.loads(line)
        if row["stage"] != "search":
            print(row["method"], "strategy", [round(x, 3) for x in row["z"]],
                  "score", round(row["score"], 3), "change in points", round(100 * row["delta"], 2))
PY
```

## How a decision works

At the beginning of a battle we fix a strategy `z = [timing, play]`. The two bots independently sample legal actions from the same observation at every decision. The selection rule uses only the sampled actions.

| Actor proposes | Clone proposes | Rule for z = [0.2, 0.8] |
|---|---|---|
| Wait | Wait | Wait |
| Cannon | Wait | Wait 20% of the time |
| Wait | Cannon | Play Cannon 20% of the time |
| Cannon | Musketeer | Play Musketeer 80% of the time |
| Cannon on tile A | Cannon on tile B | Choose B 80% of the time |

The first number measures how often the clone decides a wait/play disagreement. Increasing it can make the bot either earlier or later. The second number applies when both want to play but disagree on the action. Agreement needs no coin flip. [0, 0] always uses the actor and [1, 1] always uses the clone.

This is a deliberately small approximation to the question of when a decision matters. Two stochastic policies can disagree by chance. Neither coordinate measures uncertainty, advantage or how costly a mistake would be.

## Where to read or change the code

| File | Responsibility |
|---|---|
| [strategy_search.py](strategy_search.py) | Parse flags, choose an evaluator and print one JSON record per line |
| [policy.py](flow_search/policy.py) | Decide between the two legal proposals. Start here to change the behavioral hypothesis |
| [experiment.py](flow_search/experiment.py) | Allocate budgets, collect outcomes and choose winners before final evaluation |
| [proposals.py](flow_search/proposals.py) | Sample candidates, fit a weighted distribution and integrate the ODE |
| [demo.py](flow_search/demo.py) | Supply a reproducible synthetic objective |
| [simulator.py](flow_search/simulator.py) | Load the four models, run paired games and score terminal states |
| [test_search.py](tests/test_search.py) | Check policy behavior, sampling, evaluation separation and scoring |

To add a search method, register its name in METHODS and implement its branch in propose(). Return a NumPy array of shape (batch, 2) with entries in [0, 1]. Each evaluator returns a one-dimensional array of scores in consistent game order. Keep method selection independent of the final results.

## What the four methods measure

| Method | How it proposes strategies | What a comparison tells you |
|---|---|---|
| shared | One uniform probability used for both decisions | Can a single mixing rate help? |
| random | Two independent uniform probabilities | Does separating timing from other actions help? |
| direct | Sample a score-weighted Gaussian mixture | Does focusing on previously successful regions help? |
| flow | Solve an ODE targeting the same mixture | Can numerical transport reproduce direct sampling? |

The three two-dimensional methods start with identical candidates. Each method then uses its own history. Starting in round two, one proposal per batch remains uniform for exploration when the batch has at least two slots. Batch size one keeps its sole learned proposal. The best observed score wins, with ties going to the earliest candidate.

### How the flow works

1. Clip previous probabilities to [0.02, 0.98] and transform each with log(p / (1 - p)). This moves the search into an unbounded coordinate system.
2. Place a Gaussian at every transformed point mᵢ. Give it standard deviation σ = 0.55 and weight proportional to exp(8 × scoreᵢ). Scores range from zero to one. A ten-point advantage multiplies the weight by about 2.23.
3. Start with standard normal noise. At artificial time t in [0, 1], component i has mean t mᵢ and standard deviation r = 1 − t + tσ. This clock is unrelated to battle time.
4. For each position x, compute the posterior probability of each component using its weight and Gaussian density. Let m̄ be the posterior average center. The velocity is (m̄ + (σ − 1)x) / r. Integrate it with 48 midpoint steps and map the result through the sigmoid.
5. Direct sampling draws a center according to its weight and adds Gaussian noise of standard deviation σ. Both methods target the same fitted distribution for a fixed history. Their sampled histories can diverge after the first round.

The velocity here has an analytical formula. There is no neural flow training or gradient through the simulator. The weighted distribution depends on the collected candidates, including how often each region was sampled. The experiment does not establish that a neural flow improves PPO. For background see [Flow Matching](https://arxiv.org/abs/2210.02747) and [Energy-Weighted Flow Matching](https://arxiv.org/abs/2503.04975).

## Run against Clash bots

Use a fresh shell on a machine with the existing Hog training environment. The demo environment alone lacks PyTorch, RoyaleGym and RoyaleLearn. From the repository root, confirm the following paths exist under training/hog26.

| Path | Used for |
|---|---|
| runs/clone_1000 | Frozen XS imitation policy |
| runs/field/clone | Search opponent |
| runs/field/decks.json | Ordered list of 12 decks and archetypes |
| runs/v2/ruler | Separate final opponent |
| runs/v2/runs/XS-batch-s2/at/040M | Example actor checkpoint, replace with the intended checkpoint |

Start with a wiring check. This still runs 216 battles. One round only tests the initial sampling and cannot measure adaptive search.

```bash
cd training/hog26
source .venv/bin/activate
BOT=runs/v2/runs/XS-batch-s2/at/040M
python strategy_search/strategy_search.py --hog . --bot "$BOT" \
  --rounds 1 --batch 1 --search-pairs 1 --pairs 1 > strategy_search/smoke.jsonl
```

If that succeeds, use a new filename for the full experiment. Output redirection overwrites an existing file. This command runs serially and can take a long time.

```bash
python strategy_search/strategy_search.py --hog . --bot "$BOT" > strategy_search/pilot.jsonl
```

| Flag | Default | Meaning |
|---|---:|---|
| --hog and --bot | omitted | Supply both paths for simulator mode. Relative paths start at the current working directory |
| --rounds | 4 | Number of batches per method |
| --batch | 8 | Candidate strategies per batch, independent of PPO training batch size |
| --seed | 42 | Candidate proposal seed |
| --search-pairs | 4 | Battle seeds per deck during search, each played from both sides |
| --pairs | 50 | Battle seeds per deck during final testing, each played from both sides |

Default search cost is 4 methods × 4 rounds × 8 candidates × 12 decks × 2 sides × 4 seeds = 12,288 games. Five final policies play 1,200 games each. Total cost is **18,288 games**. No checkpoints are written. The actor baseline still samples both policies for consistency, so do not use its runtime as standalone actor latency.

## Interpret the output

Each line is a JSON object. Default runs have 128 search rows followed by five final rows. Search records include a one-based round number. Final rows use stage test or synthetic_test. The mode field labels every row.

- z lists timing first and play second. The actor row is the baseline.
- score is the mean outcome. Wins earn 1, draws 0.5 and losses 0. A nonterminal game raises an error.
- delta is the paired mean change from the actor. A delta of 0.025 means +2.5 percentage points.
- deck_names labels the by_deck means. Simulator outcomes are ordered by deck, then blue and red, then increasing battle seed. These fields are null in the demo.
- Search seeds start at 100000 and test seeds at 900000. The same battle seeds and sampling streams recur across strategies. Changing --seed changes proposals only.

Compare winners on the final panel. A high search score can reflect luck. For uncertainty, resample whole seed blocks together across both sides and all decks, preserving the pairing between policies. Repeat across actor checkpoints and proposal seeds. The ruler has been used in earlier model selection, so confirm promising results against fresh opponents before claiming generalization.

## Troubleshooting

- Missing common or v2_config usually means --hog points at the wrong folder. It should contain both common.py and v2_config.py.
- Missing checkpoints or decks.json means the machine lacks run artifacts or the actor path needs updating. The repository alone is enough for the demo.
- After a RoyaleLearn upgrade, check the private _rng attribute used in v2_lookahead.load and verify WAIT still equals zero. Confirm winner codes and compare the actor with v2_eval.py on comparable seeds. The pilot follows the lookahead convention for terminal draws and rejects truncated games.
- The unit tests use NumPy and a simulated terminal state. They cannot validate installed package versions, model compatibility or real-game performance.
