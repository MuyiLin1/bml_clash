# CV -> bot bridge and live play

Turns what clashvision reads off the screen into the exact input our bot was trained on, and turns the
bot's answer into two taps (a card in the hand, then a tile).

```
screen -> clashvision -> cv_bridge.Bridge.observe -> bot -> Bridge.move -> tap (adb or mouse)
```

| file | what it is |
|---|---|
| `cv_bridge.py` | the converter. Builds a RoyaleGym `BattleState` from a clashvision frame and uses RoyaleGym's own observation builder and action parser, so the input cannot drift from training. |
| `unit_hp.py` | reads troop and building health from the health bars clashvision detects: matches each bar to the unit below it and measures how full it is. |
| `live_play.py` | runs the whole loop on a video, BlueStacks/Android (adb), or a desktop window (mouse). Prints moves only unless `--tap adb` / `--tap mouse`. |
| `test_bridge.py` | compares the converter's input with the simulator's own input, frame by frame. `--noisy` adds screen-reading mistakes; `--bot FOLDER` asks a trained bot both ways. |
| `test_live.py` | closed loop: the simulator plays the phone; moves go through `live_play.Player` and taps go back into the game. Must match the bot playing directly, move for move. |
| `test_unit_hp.py` | checks `unit_hp.py` on drawn images (bars at known fill levels). Not yet checked on real screenshots. |
| `replay_cards.json`, `katacr_classes.json` | name tables (clashvision names -> engine names). |

## Results (Nov 24, RoyaleGym 0.1.30 / RoyaleSim 0.1.53)

Perfect screen reading (health bars and spells included), 3 games, 1,842 decisions:
- legal-move mask 100%, move decoding 1633/1633
- every vector section 100% except `king_active` 98.9%
- board maps 99.96-100% (health and spell layers 100%; the rest is deploy timers and stuns)

Noisy screen reading (whole-number elixir, positions off by up to 0.4 tile, 10% of units missed,
health bars up to 5% off or missed 1 time in 5): board maps 99.5-100%, own elixir 95.4% (within 0.02),
enemy memory 98.3-99.9%.

Health-bar reader on drawn images: 4/4 bars matched to the right unit, fill read within 0.01.

Closed loop (`test_live.py`), 5 scripted bots x 3 games: 15/15 games identical to direct play.

## Run (from this folder)

```bash
python test_bridge.py 4                    # perfect screen reading
python test_bridge.py 4 --noisy            # with screen-reading mistakes
python test_bridge.py 2 --bot ../runs/clone_1000   # does the trained bot pick the same move?
python test_live.py 3 --bot defend         # closed loop
```

Live play needs clashvision (`pip install "clashcv[ml] @ git+https://github.com/peachappellejuic/clashvision"`,
then `python -m clashcv download-weights`). See the top of `live_play.py` for examples.
**Friendly battles only, never ladder, and only after the team agrees (Supercell terms of service).**
