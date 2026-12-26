# Offline physics audit

Run `python physics_audit.py` from this directory. The script writes `physics-audit.json`.
The original port came from [Clash AI PR #1](https://github.com/avahsueh1/clash-ai/pull/1). The latest comparison below uses bml_clash commit 6950da9 as its baseline. Older sections and the JSON's previous_hp_error field use earlier baselines from the original repository.

## Overtime verdicts and playback endpoints

Both replays now match the recorded winner and crown score using the usual victory rules. All 92 and 67 commands still run. Times are seconds on the command clock.

| Row | Previous verdict | Current verdict | Playback endpoint | Raw gap | Estimated live end | Simulation minus estimate |
|---|---:|---:|---:|---:|---:|---:|
| 15 | 244.70 | 246.70 | 251.55 | 4.85 | 247.00 | -0.30 |
| 33 | 205.80 | 207.25 | 211.05 | 3.80 | 206.50 | +0.75 |

### Why the winner changed

On row 15 the far Princess Tower started a full windup as a Goblin Barrel landed, even though it was idle and the Goblin was still deploying. Its arrow arrived after the Goblin dealt 192 damage at 180.50 s. The final blue Rocket then destroyed a tower that should have survived with 154 HP.

An idle tower can now overlap up to 0.50 s of its first windup with an opponent's remaining deployment. This is a fitted approximation. A reload in progress and attacks against already deployed troops keep their previous timing. Set Knobs.tower_deploy_aim to zero to reproduce the previous rule. In the new trace the two tower arrows hit at 179.95 and 180.20 s. Blue's last Rocket leaves 154 HP and red wins by Rocket at 246.70 s. Five of six tower values match. The remaining blue tower has 4,001 HP versus 4,084 recorded. On row 33 the decisive 269 damage lands on a tower with 246 HP remaining. Blue still wins 1-0.

### How the timing estimate works

I inspected train rows 0 through 199 of [IL_Replay](https://huggingface.co/datasets/VanguardX101/IL_Replay), config replays. To reproduce, parse payload_json and group replay.duration.timeline_seconds by final crown score. All 200 durations fall on a 0.05 + 0.50n second grid. Among them, 31 end at 184.55 seconds, all with unequal crowns below three and the latest command at 179.90 seconds. The spike is consistent with regulation at 180 plus 4.55 seconds of playback overhead.

The audit subtracts that estimated offset only for a separate comparison against actual overtime verdicts. The endpoint field does not identify the lethal tick. Applying the regulation offset in overtime is a hypothesis and the residuals are estimates. The engine never waits for a recording to finish. No command, winner or HP value is shifted. Rows that hit the replay cutoff without a verdict get no timing estimate.

### Five-match calibration results

| Row | Previous absolute HP error | Current |
|---|---:|---:|
| 15 | 727 | 83 |
| 25 | 2,998 | 2,998 |
| 33 | 1,383 | 1,237 |
| 1365 | 6,839 | 6,936 |
| 4254 | 9,871 | 9,871 |
| Total | 21,818 | 21,125 |

Overall error fell 3.2%, with a 97 HP regression on row 1365. Exact scores rose from 1/5 to 2/5. No match reproduced all tower HP. Natural playback applied 222/223 commands, with one unsupported ability. These replays guided the tuning. The clock sample provides no independent verification of combat timings.

## Historical normal gameplay after the overtime fixes (4485e1c to 6950da9)

Both games now remain tied at regulation and reach every recorded command under the normal win rules. No clock or victory condition changed. The simulator still calls the result before the recording ends.

| Row | Commands before and after | Last command | Prior end | Current end | Recorded endpoint | Simulated vs recorded crowns (blue-red) |
|---|---:|---:|---:|---:|---:|---|
| 15 | 58 to 92/92 | 242.80 s | 180 s | 244.70 s | 251.55 s | 1-0 vs 0-1 |
| 33 | 53 to 67/67 | 204.10 s | 180 s | 205.80 s | 211.05 s | 1-0 vs 1-0 |

In row 15, building seekers could prefer a large tower over a closer Cannon. Logs could also roll past the landing area before Goblins spawned. Seekers now rank eligible buildings by center distance, Barrel formations face the caster, and the Log has a 0.5 s launch estimate based on [archived projectile data](https://github.com/RoyaleAPI/cr-api-data/blob/master/docs/json/cards_stats.json). The replay adapter also models an [evolved Cannon barrage](https://royaleapi.com/blog/cannon-evolution-new-card-2024-november?lang=fr) with [level-dependent damage](https://liquipedia.net/clashroyale/Cannon_Evolution) and one hit per target. Row 15 remains sensitive to a single extra Goblin hit on the red tower.

In row 33, bridge routing changed which lane the Princess could defend. Ground units now retain their approach offset within bridge clearance. Princess and Firecracker use center distance against troops for fixed-point shots.

| Row | Previous absolute tower HP error | Current |
|---|---:|---:|
| 15 | 1,349 | 727 |
| 25 | 3,566 | 2,998 |
| 33 | 4,287 | 1,383 |
| 1365 | 6,383 | 6,839 |
| 4254 | 9,871 | 9,871 |
| Total | 25,456 | 21,818 |

Across five usable matches, mean absolute error fell from 848.53 to 727.27 HP per tower (14.3%). Exact crown scores stayed at 1/5 and exact tower sets at 0/5. Row 1365 regressed by 456 HP. Natural and diagnostic runs both applied 222/223 commands, up from 174 in natural play. One hero activation remains unsupported. No commands were lost to early verdicts.

These matches guided the changes. They are a small calibration sample, with different command coverage before and after. The recordings lack frame-level positions and health. Launch timing, targeting, barrage geometry and inferred evolution cycles remain estimates. The endpoint gaps of 6.85 and 5.25 seconds remain unexplained.

## Historical early endings and replay coverage

At 4485e1c both games ended at regulation. They arise when simulated tower losses give one side a crown lead before the recording ends. The simulator correctly ends an uneven game at regulation or on the first overtime lead. The earlier validator dropped all subsequent commands, which prevented a full timeline comparison.

| Row | Recorded endpoint | Original simulated end | New natural end | New diagnostic endpoint | Commands in diagnostic |
|---|---:|---:|---:|---:|---:|
| 15 | 251.55 s | 198.95 s | 180 s | 251.55 s | 92/92 |
| 33 | 211.05 s | 180 s | 180 s | 211.05 s | 67/67 |

In commit 132d54b, row 15 ended when a Rocket destroyed the red Princess Tower after Goblin Barrel hits and Log chip damage. Some defensive Logs had already moved past the landing area. Row 33 lost a blue tower around 164.7 s after Giant Skeleton and Minion attacks. The defending Princess could never fire because the legacy export supplied zero damage. Firecracker had the same defect. The [legacy data](https://github.com/RoyaleAPI/cr-api-data/blob/master/docs/json/cards_stats.json) uses a decorative Princess projectile and a separate Firecracker explosion.

The update restores [Princess splash](https://liquipedia.net/clashroyale/Princess) and [Firecracker fragments](https://liquipedia.net/clashroyale/Firecracker), uses [Goblin Barrel deployment time](https://liquipedia.net/clashroyale/Goblin_Barrel), and applies the [June Log tower adjustment](https://supercell.com/en/games/clashroyale/blog/release-notes/june-balance-changes-2026/). The fragment fan and recoil are approximate. The old air-defense failure is resolved, but ranged troops can now remain uncontested for too long. In both updated games red loses a tower before regulation ends, at 159.50 and 140.85 s respectively. Row 15 is further from the recorded endpoint. The logs do not show the real positions, intermediate HP or exact defense timings needed to distinguish pathing, missed counters and variant effects.

### Two separate comparisons

- **Natural play** uses the original match rules. Compared with 132d54b, absolute HP error across 30 tower values fell from 30,439 to 25,456 (16.4%). Applied commands fell from 182 to 174 of 223. Exact crown scores rose from 0/5 to 1/5. The shorter timeline confounds that HP improvement.
- **Timeline diagnostic** keeps the first simulated verdict, then allows the evaluator to continue through a crown lead. It stops at king destruction, maximum match duration, or the recorded endpoint. Post-verdict actions are counterfactual and never count toward natural match accuracy. It applied 222/223 commands with zero discarded after early finishes. The remaining command was an unconfirmed hero ability. The diagnostic HP error was 29,807.

Run `python physics_audit.py` for both results. Use `python validate_replays.py --input replay-validation.json --allow-unsupported --follow-timeline` for a standalone diagnostic. Omit `--follow-timeline` for normal play. The JSON records the first verdict and all tower losses. Compare the current run with [the preceding audit](https://github.com/avahsueh1/clash-ai/blob/132d54bb471ccd843b48e22de2e065045dc27409/physics-audit.json) for the preceding snapshot. Historical sections below refer to the earlier runs.

## Historical targeting, movement, timing and orientation

The previous score of 48,524 included a lane-label mismatch. The validator now maps simulated towers back to raw replay X when the recording marks inversion. The transform agrees with the raw and native X coordinates on all available placements. Row 15 supports the interpretation because the concentrated Rocket and Goblin Barrel casts hit the opposite native lane from the reported damaged tower. The replay data does not independently specify the final HP convention, so a one-lane recording would help confirm it.

Re-scoring the saved prior results without changing gameplay reduces total absolute HP error to 33,658. The updated engine scores 30,439, a further 9.6% reduction. Mean absolute HP error per tower fell from 1,121.9 to 1,014.6 on the corrected basis. Only three of five games improved. The exact crown scores deteriorated from 1/5 to 0/5. No game matched all tower HP values.

| Row | Old published error | Old error with corrected lanes | New error | Commands applied before → after |
|---|---:|---:|---:|---:|
| 15 | 16,221 | 1,355 | 1,850 | 84 → 66 |
| 25 | 3,408 | 3,408 | 4,953 | 44 → 44 |
| 33 | 8,738 | 8,738 | 7,382 | 67 → 53 |
| 1365 | 9,728 | 9,728 | 6,383 | 11 → 11 |
| 4254 | 10,429 | 10,429 | 9,871 | 8 → 8 |
| Total | 48,524 | 33,658 | 30,439 | 214 → 182 |

Rows 15 and 33 ended 52.6 and 31.05 seconds before their respective comparison times. This left 40 commands after the simulated finishes. One unsupported ability was skipped. Across the remaining three games with unchanged command coverage, error fell from 23,565 to 21,207 (10.0%). Those games include two recorded three-crown finishes that the engine still misses. Neither comparison is a held-out estimate.

- Targeting now drops invalid or out-of-range defender locks before scanning, retains valid locks and uses the current target to break equal-distance ties. The controlled check moves a live target beyond range while a replacement is nearby.
- Ground units choose bridges using approach and exit distances. They stay on the current bridge while crossing and steer around solid buildings. A Knight starting directly behind its own Princess Tower used to advance about 1.8 tiles in 10 seconds. It now advances about 9.1 tiles in the same test. Local obstacle avoidance can still fail in crowded layouts.
- The first attack uses hit interval minus preload with a minimum of one simulation tick. Cooldowns advance while idle. See [RoyaleAPI on first hits](https://royaleapi.com/blog/secret-stats?lang=en). Controlled first attacks take 0.50 s for Knight and 0.60 s for Hog Rider. The tests distinguish projectile launch from impact.
- In sequential runs, timing alone scored 30,101 on corrected lanes. The targeting change left that score unchanged. Routing raised it by 338 HP to 30,439 while resolving the stuck-unit test. The effects depend on update order. Retain the timing and routing caveats when using this simulator for training.

The current audit reads `physics-pre-movement.json` and writes `physics-audit.json`. Re-run with `python physics_audit.py`. Run `python ../tests/test_engine.py` and `python -m unittest test_replay_variants` for 34 engine tests and five replay tests. The next useful comparison is a timestamped video of the first tower loss in rows 15 and 33. These command logs alone cannot verify intermediate movement, targeting or per-hit timestamps.

## Historical card coverage and damage update

The same five usable replays produced 22.3% less absolute tower HP error after adding card support. Mean error across all 30 final tower values fell from 2,080.6 to 1,617.5 HP. Four matches improved and one got worse. Both runs matched the exact crown scores once and all six tower HP values zero times.

| Row | Commands before | Commands now | HP error before | HP error now |
|---|---:|---:|---:|---:|
| 15 | 25/92 | 84/92 | 16,463 | 16,221 |
| 25 | 28/44 | 44/44 | 3,359 | 3,408 |
| 33 | 33/67 | 67/67 | 13,534 | 8,738 |
| 1365 | 8/11 | 11/11 | 16,458 | 9,728 |
| 4254 | 6/9 | 8/9 | 12,604 | 10,429 |
| Total | 100/223 | 214/223 | 62,418 | 48,524 |

The simulator ended before eight remaining commands in row 15. One ability activation in row 4254 lacked an authoritative source and was skipped. Unplayed cards and unsupported variant keys remain visible in the deck diagnostics. Row 4089 still lacks starting tower levels and stays excluded.

The replay driver now resolves a base action to one matching deck entry and keeps its recorded level. It labels all 59 variant plays. Of those, 52 use base behavior because the special effects are unimplemented. For Goblin Barrel and Skeletons, a known form overrides the two-cycle assumption. The logs have unknown forms, so five base plays and two evolved barrels were inferred. The evolved barrel mirrors a decoy group across the arena. Evolved Skeletons replicate on attack up to eight. No inferred evolved Skeletons occurred in these matches. Strict replay validation still rejects variant decks.

With cycle inference disabled the total error was 48,021, or 503 HP lower. This difference concerns only one match. Check actual evolution timing and decoy landing positions before relying on the inferred cycle. The main comparison keeps inference on. The results reflect combined changes to action coverage and mechanics. They do not isolate improvements in movement physics.

### Calibration and limitations

- The June 2026 [Supercell spell changes](https://supercell.com/en/games/clashroyale/blog/release-notes/june-balance-changes-2026/) anchor level 11 tower damage. The replay profile uses rounded 25% Fireball damage. It gives 172 at level 11 and 275 at level 16, matching the total King HP loss in row 1365. This row informed calibration and cannot independently verify it. [September changes](https://supercell.com/en/games/clashroyale/blog/release-notes/september-balance-changes-2027/) further reduced Fireball tower damage. The selected profile applies to all games in this checkout.
- A Balloon drops one bomb at its death position. Controlled tests verify the three-second delay, radius, friendly exclusion, and 240/384 damage at levels 11/16. No eligible match used Balloon. See [Balloon attributes](https://liquipedia.net/clashroyale/Template%3AAttributes/Balloon).
- New base cards include Rocket, Lightning, Earthquake, Freeze, Goblin Barrel and Berserker. Projectile travel, strike timing, hitboxes, deployment geometry, status effects and some per-level scaling are approximations. Freeze only had a play in the excluded match. Sources include [RoyaleAPI data](https://github.com/RoyaleAPI/cr-api-data/blob/master/docs/json/cards_stats.json), [Berserker](https://liquipedia.net/clashroyale/Berserker), [Lightning](https://liquipedia.net/clashroyale/Lightning), [Earthquake](https://liquipedia.net/clashroyale/Earthquake), [Goblin Barrel evolution](https://liquipedia.net/clashroyale/Goblin_Barrel_Evolution) and [Skeletons evolution](https://liquipedia.net/clashroyale/Skeletons_Evolution).
- Run `python ../tests/test_engine.py` and `python -m unittest test_replay_variants`. The saved comparison input is `physics-pre-cards.json`. Repeating the audit also runs the no-inference comparison.

## Historical results after the three earlier fixes

The absolute final HP error summed over six towers in five partial matches fell from 63,048 to 62,418. Mean absolute error per tower fell from 2,101.6 to 2,080.6 (1.0%). Both runs matched crowns in 1/5 games and all six tower values in 0/5 games. The same commands were applied in both runs.

All 630 HP of improvement came from row 33. Its opponent right Princess Tower ended at 3,388 instead of 4,018 against a recorded 0. Disabling the fuse delay alone restored 4,018. The match included four Giant Skeleton plays. This is a small sample with missing actions, so it cannot establish general accuracy. The replay logs contain no independent fuse timestamps.

| Controlled check | Before | After |
|---|---:|---:|
| Giant Skeleton and Bomb Tower first damage | 1 tick | 60 ticks |
| Skeleton Barrel container first damage | 1 tick | 12 ticks |
| Displacement from a defeated Knight | 0.30 tiles | 0 tiles |
| Unresolved victims in two entity orders | 1 and 0 | 0 and 0 |

Run `python ../tests/test_engine.py` to check the fixes. All 23 tests passed, including three new regression tests that failed on the original engine. The final-tick test checks that a death blast scores before overtime. Compare the saved `physics-baseline.json` with `physics-pre-cards.json` for the earlier comparison.

## Original replay coverage

The two bundled inputs contain six distinct matches. Row 4089 has level 0 for both towers and is excluded because the engine would silently use the lowest HP table entry. The remaining five have level 16 towers. The validator uses recorded commands at 20 Hz and bypasses hand and elixir validation.

| Row | Applied / recorded | Skipped | After simulated end | First skipped (s) | Recorded crowns, team vs opponent | Simulated |
|---|---:|---:|---:|---:|---|---|
| 15 | 25 / 92 | 33 | 34 | 9.90 | 0–1 | 0–1 |
| 25 | 28 / 44 | 16 | 0 | 18.90 | 1–0 | 0–0 |
| 33 | 33 / 67 | 20 | 14 | 15.55 | 1–0 | 0–1 |
| 1365 | 8 / 11 | 3 | 0 | 9.75 | 3–0 | 0–0 |
| 4254 | 6 / 9 | 3 | 0 | 28.30 | 0–3 | 0–0 |

No match reproduced all final tower HP. Only 100/223 commands ran. The validator skipped 75, and two simulated matches ended before 48 further commands. These counts measure replay coverage. They cannot establish a physics error rate. Some skips come from base action names paired with evolution or hero deck entries. Verify card form before substituting a base card. Check left/right orientation against a known single-lane hit before interpreting lane errors.

### Original Fireball calibration candidate

Row 1365 contains a level 16 opponent Fireball at 16.20 s aimed at (10.5, 0.5). Assuming the engine's 7,728 starting King HP, the recorded 7,453 final HP implies 275 total damage. Replaying only that spell deals 1,101 × 0.30 = 330.3. This exceeds the entire recorded loss by 55.3. The replay lacks per-hit measurements. Verify starting HP, balance version, and the tower damage multiplier in a controlled single-cast recording before changing stats.

## Pre-fix engine behavior

These probes check internal consistency independently of replay accuracy.

- Giant Skeleton and Bomb Tower bombs damage a frozen Knight one tick after spawning (0.05 s). The data specifies 60 ticks (3 s) for deployment. Skeleton Barrel's container also hits on tick 1 with 12 ticks configured. These zero-HP entities bypass the deployment countdown in `Game.step` and enter `_resolve_deaths` immediately. Verify the intended fuse times on video. Balloon lists a bomb with spawn count zero and produced no explosion in 4 s. Check the data importer's spawn-count handling.
- A zero-HP Knight pushes a frozen live Knight 0.30 tiles before cleanup. The collision pass runs before death resolution and includes both units. Exclude defeated units from collision pairs and check knockback separately.
- An Ice Golem's death blast kills a 1-HP Knight. If the Knight was inserted first, it stays in the entity list at zero HP until the next pass. Reversing the order removes it immediately. Resolve chained deaths to completion and check crown timing on the final regulation tick.

## Next measurements

Record a level-matched single Fireball and an isolated death bomb beside a stationary target. Capture starting HP, first damage frame, death frame, frame rate and game version. For pathing, record a single undefended Hog Rider from a known tile, tracking bridge entry, first tower contact and each hit. The bundled command logs have no frame-by-frame positions. Keep these measurements separate from policy training.
