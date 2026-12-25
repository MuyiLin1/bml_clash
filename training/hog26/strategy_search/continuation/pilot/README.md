# V3 head fine-tuning pilot

**Keep the original checkpoint.** Flow changed the policy head but produced the same 24 game outcomes as V3. This test used one fresh seed, 3500421, each of the 12 field decks and both seats against the ruler. The 23/24 result is specific to this panel. The original 1,200-game score was 86.08%.

| Run | Decisions per seat per window | Accepted updates | Full-game score |
|---|---:|---:|---:|
| V3 original | — | — | 23/24 |
| Pure self-play direction | 32 | 0/8 | 23/24 |
| Fixed replay guidance | 32 | 1/8 | 19/24 |
| Random search | 32 | 4/8 | 21/24 |
| Flow search | 32 | 3/8 | 23/24 |
| Fixed replay guidance, longer windows | 128 | 0/2 | Unchanged weights, no separate evaluation |

Each training arm used 2,048 seat decisions across four Hog mirror games. Both seats contributed. None of these short runs reached the full duration of a regulation game. The rollout boundary used the original critic. The pure control and long guided run rejected all updates. They do not establish how full-network PPO would perform. The three other exports changed 11 head tensors each and zero trunk tensors.

**Speed**. Six alternating repetitions on a single cached window gave a median of 1.094 s for flow and 1.075 s for random with eight candidates each. Neither found an acceptable step on that window. The end-to-end short guided run took 25.7 s versus 35.5 s for long guided. CPU contention varied, and changing the horizon changed how many update attempts and replay samples fit in the decision budget. This cannot establish that shorter horizons speed up learning.

**Data**. One shard of mixed replay data supplied 1,819 eligible rows after filtering for the full visible Hog deck. The eight short guided windows sampled 1,024 rows across updates with possible reuse, including 111 non-wait decisions. Only five distinct group IDs were represented in the eligible pool. The data does not establish that every Hog action came from a tracked professional.

**Next comparison**. Use multiple independent training seeds, the full demonstration set and fresh evaluation seeds. Test the short and long settings at matched decision and wall-time budgets. Evaluate on additional opponents before replacing the baseline. Recheck package versions before comparing CPU and CUDA results.

[Instructions and pseudocode](../README.md) · [Matched scores](games.csv) · [Training logs](training.json) · [Cached timing samples](timing.json)
