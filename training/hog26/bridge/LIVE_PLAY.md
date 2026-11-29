# Testing the bot on a real game screen

This folder connects our trained bot to a real Clash Royale screen:

```
screen or video --> clashvision (reads troops, health bars, spells, hand, elixir, towers, clock)
                --> cv_bridge.py (turns that into the exact input the bot was trained on)
                --> the bot (picks a move: wait, or a card and a tile)
                --> two taps (the card, then the tile)   [only with --tap]
```

Everything has been tested inside the simulator (see "Part 1"). **Nothing has been tried on a real
screen yet: that is your job.** Start with a recorded video (Parts 2-4). The game is only touched in
Part 5, and only after the team agrees.

**Rules:** friendly battles only, never ladder. Do not use `--tap` until the team has agreed
(Supercell's terms of service). Watching and recording videos is fine.

---

## Part 0: setup (once)

Easiest place to run this is William's PC (`ssh bruinml`): the Python environment and the trained bots
are already there. Your own computer also works if it is **Linux (x86-64) or an Apple Silicon Mac**
(RoyaleSim ships for those; Windows has not been checked).

On William's PC:

```bash
cd ~/bml_clash/training/hog26 && source .venv/bin/activate
uv pip install -e "$HOME/bml_clash/clashvision[ml,ocr]"     # Peach's clashvision (cloned into bml_clash)
cd bridge
python -m clashcv download-weights --out weights            # clashvision's trained models, about 80 MB
```

The download is slow on that machine (about 30 KB/s): run it inside `tmux`.

The trained bots are in `~/bml_clash/training/hog26/runs/`:
- `runs/clone_1000`: copied from 1,000 pro Hog 2.6 games
- `runs/selfplay`: the self-play bot (its newest checkpoint; beats the clone 82 of 100). Use this one.

---

## Part 1: self-tests (no game, about 1-2 minutes each)

From `~/bml_clash/training/hog26/bridge`:

```bash
python test_bridge.py 2                       # converter vs the simulator's own input
python test_bridge.py 2 --noisy               # same, with fake screen-reading mistakes
python test_live.py 3 --bot defend            # full live-play path, simulator as the "phone"
python test_bridge.py 2 --bot ../runs/selfplay | tail -n 5   # does the trained bot pick the same moves?
python test_unit_hp.py                        # health-bar reader on drawn test images
```

What you should see:
- `test_bridge.py 2`: almost every line `100.00%` (a few at 99.9%; `king_active` about 98%).
- `--noisy`: 95-100%.
- `test_live.py`: `3/3 games identical`.
- `--bot`: `same exact move` close to 100%.
- `test_unit_hp.py`: `PASS`.

If any of these fail, stop and send the output to Muyi.

---

## Part 2: record a match

What the video must be:
- **You play Hog 2.6, exactly this deck:** Hog Rider, Musketeer, Cannon, Ice Golem, Ice Spirit,
  Skeletons, Fireball, The Log. The bot only knows this deck. The opponent can play anything.
- **Your side at the bottom** (always true for your own matches).
- The **whole phone screen, portrait, unedited**: no cropping, no face cam, no overlays.
- iPhone: Control Centre > Screen Recording. Or open a match from your battle log and record its replay.

Copy it to William's PC (from your computer):

```bash
scp match.mp4 bruinml:~/bml_clash/training/hog26/bridge/
```

---

## Part 3: check that clashvision reads the video correctly

From `~/bml_clash/training/hog26/bridge` on William's PC:

```bash
python -m clashcv extract-frames match.mp4 frames --every 300     # one picture every ~10 s
ls frames                                                          # pick one from mid-match
python -m clashcv calibrate frames/match_000003.jpg --out overlay.png --dump my_screen.yaml
python -m clashcv annotate match.mp4 labelled.mp4 --weights weights/best.pt --cards weights/cards.pt --ocr
```

Copy `overlay.png` and `labelled.mp4` to your computer (`scp bruinml:~/bml_clash/training/hog26/bridge/overlay.png .`) and look:
- `overlay.png`: the drawn boxes should sit on the hand cards, the elixir bar, the tower health bars,
  and the grid on the arena. If they are off, edit the numbers in `my_screen.yaml`, run `calibrate`
  again with `--config my_screen.yaml`, and from then on add `--config my_screen.yaml` to every command.
- `labelled.mp4`: troops should have boxes with the right names and sides; the hand and elixir should be right.

---

## Part 4: run the bot on the video (no game touched)

```bash
python live_play.py match.mp4 --bot ../runs/selfplay --weights weights/best.pt --cards weights/cards.pt \
       --ocr --log match_moves.jsonl
```

(Add `--config my_screen.yaml` if you made one in Part 3.)

It prints one line for every card the bot would have played:

```
[   12.5s] HogRider     slot 0 -> tile (14, 15)   (elixir 7, hand ['hog-rider', 'musketeer', ...])
```

and at the end: `names the bot could not use (report these): ...`.

`match_moves.jsonl` has one line for every half second: clock, elixir, hand, number of units seen,
and the bot's move.

What to check and report:
1. Are the **hand** names right most of the time? (compare with the video)
2. Is **elixir** right? Is the **clock** read (not `null`)?
3. Does the bot play a sensible number of cards (a few dozen a match), at sensible moments?
4. Any names in the "could not use" line?

Send Muyi: the printed output, `match_moves.jsonl`, `labelled.mp4`, and your notes.

---

## Part 5: BlueStacks (only after the team agrees)

The bot runs on the same computer as BlueStacks, so this needs an Apple Silicon Mac (BlueStacks Air)
or a Linux PC with an Android emulator. Windows: RoyaleGym not checked.

1. Install BlueStacks, then Clash Royale inside it, signed in to a test account.
2. BlueStacks settings: Display > **Portrait 1080 x 1920**; Advanced > **Android Debug Bridge (ADB): on**.
3. Install `adb` (Mac: `brew install android-platform-tools`), then `adb connect 127.0.0.1:5555`.
4. Watch only (no taps), with a friendly battle on screen:
   ```bash
   python live_play.py adb:127.0.0.1:5555 --bot ../runs/selfplay \
          --weights weights/best_int8_openvino_model --cards weights/cards.pt --ocr
   ```
5. Only if step 4 looks right, and the team has agreed: add `--tap adb --serial 127.0.0.1:5555`.
   Start it when the battle starts; stop with Ctrl+C.

---

## Troubleshooting

| problem | fix |
|---|---|
| taps or boxes land in the wrong place | Part 3: `calibrate`, fix `my_screen.yaml`, pass `--config my_screen.yaml` |
| hand always `empty` | `--cards weights/cards.pt` missing or wrong path |
| no troops seen (`units: 0`) | `--weights` missing or wrong path |
| clock is `null` | add `--ocr` (needs `clashcv[ocr]`, installed in Part 0) |
| bot never plays | do not use `--greedy`: the bot must sample its moves, as in training |
| too slow live | use `weights/best_int8_openvino_model` instead of `best.pt` |

## Files

| file | what it is |
|---|---|
| `live_play.py` | the program above |
| `cv_bridge.py` | the converter (screen reading -> bot input; bot move -> taps) |
| `unit_hp.py` | reads troop health from health bars |
| `test_*.py` | the Part 1 tests |
| `README.md` | technical notes and test results |
