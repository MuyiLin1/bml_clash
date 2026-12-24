# V3 selector pilot

**Keep the original actor.** Across 48 matched simulator conditions the trained selector lost 21 games the actor won and won two the actor lost. All other results agreed. The two seed blocks gave the same direction of change.

| Policy | Seed 2000042 | Seed 2000043 | Overall |
|---|---:|---:|---:|
| S-batch8k-s0 at 75M | 21/24 | 20/24 | 41/48 (85.4%) |
| Untrained fair mix | 19/24 | 20/24 | 39/48 (81.3%) |
| Trained selector | 12/24 | 10/24 | 22/48 (45.8%) |

Each condition is a deck, seat and seed. Two seeds × 12 field decks × both seats gave 48 conditions and 144 total games. No draws occurred. The selector scored 39.6 percentage points below the original and 35.4 below the untrained mix. This small pilot measures one selector training run against the fixed ruler. It does not measure a change to PPO training or the contribution of a flow optimizer.

Training used four source matches and four validation matches. Only two of eight sampled decisions gave a nonzero average difference between the two moves. Both favored the clone. The selector also used a KL anchor favoring the clone. These are possible explanations for the drop, not an attribution. Next compare the same setup with a conservative actor anchor and more source matches before spending games on strategy search. Use fresh test seeds.

## Reproduction

From training/hog26/strategy_search, with the [research environment](../README.md) and external checkpoints installed, run in Bash or Zsh. The pilot used parallel deck workers on the same evaluation panel. The command below runs it serially.

```bash
players=(
  --actor ../runs/v3/runs/S-batch8k-s0/at/075M
  --clone ../runs/clone_1000 --field ../runs/field/clone
  --ruler ../runs/v2/ruler --decks ../runs/field/decks.json
)
python -m research train "${players[@]}" --seed 42 --games 4 --branches 2 --repeats 2 \
  --rounds 1 --backward --mirror --out experiments/pilot-train
python -m research compare "${players[@]}" --seed 42 --model experiments/pilot-train/models.pt \
  --selector-only --test-pairs 2 --out experiments/pilot-test
```

[Paired game scores](Paired-battles.csv) · [Training diagnostics](Selector-training.json)
