"""Play Clash Royale with our bot through clashvision, on BlueStacks (or any Android device/emulator with adb).

    screen -> clashvision (units, hand, elixir, towers, clock)
           -> cv_bridge (the bot's input, built the same way as in training)
           -> bot -> cv_bridge (hand slot + tile) -> tap

FRIENDLY BATTLES ONLY, never ladder, and only after the team agrees (Supercell's terms of service).
By default nothing is tapped: the script prints the move it would make (--tap none).

Examples
  # 1. no game needed: run on a recorded match video, print the bot's moves
  python live_play.py match.mp4 --bot ../runs/clone_1000 --weights W/best.pt --cards W/cards.pt --ocr

  # 2. BlueStacks with adb turned on (Settings > Advanced > Android Debug Bridge), watch only
  adb connect 127.0.0.1:5555
  python live_play.py adb:127.0.0.1:5555 --bot ../runs/clone_1000 --weights W/best_int8_openvino_model \
         --cards W/cards.pt --ocr

  # 3. same, and let the bot tap (friendly battle open on screen)
  python live_play.py adb:127.0.0.1:5555 ... --tap adb --serial 127.0.0.1:5555

  # 4. iPhone through macOS iPhone Mirroring (or any window): capture a screen region, click with the mouse
  python live_play.py screen:LEFT,TOP,WIDTH,HEIGHT ... --tap mouse      (experimental, needs mss + pyautogui)

--bot takes a trained bot folder (runs/clone_1000, runs/selfplay, a checkpoint folder) or a scripted bot
name (first-affordable, defend, push, patient, random, noop) for testing.
Start the script when the battle starts; stop it with Ctrl+C.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cv_bridge import Bridge, CVFrame, Move  # noqa: E402

DECK = ["HogRider", "Musketeer", "Cannon", "IceGolemite", "IceSpirits", "Skeletons", "Fireball", "Log"]  # = ../common.py
COLS, ROWS = 18, 32
SCRIPTED = ("noop", "random", "first-affordable", "defend", "push", "patient")


def build_env():
    from royalegym import make_env
    return make_env(deck=DECK)


def load_policy(spec: str, greedy: bool = False, seed: int = 0):
    """obs -> action. A scripted bot name, or a trained bot folder."""
    if spec in SCRIPTED:
        from royalegym import ladder
        bot, rng = dict(ladder())[spec], np.random.default_rng(seed)
        return lambda obs: int(bot.act(obs, obs["action_mask"], rng))
    from royalelearn import Learner
    bot = Learner.load_policy(spec, greedy=greedy)     # sampled by default, as it was trained and tested
    return lambda obs: int(bot(obs))


class Player:
    """One match: screen reading in, a tap out. Call ``decide`` every 0.5 s of game time."""

    def __init__(self, policy, cooldown: int = 1):
        self.bridge, self.policy, self.cooldown = Bridge(build_env), policy, cooldown
        self.reset()

    def reset(self) -> None:
        self.bridge.reset()
        self.wait = 0

    def decide(self, gs, frame=None) -> tuple[tuple[int, tuple[int, int]] | None, Move | None]:
        """gs: clashvision's GameState (or a CVFrame); frame: the screen image, to read units' health bars.
        Returns ((slot, (col, row)) to tap or None, the bot's move)."""
        f = gs if isinstance(gs, CVFrame) else CVFrame.from_clashcv(gs, frame)
        obs, s = self.bridge.observe(f)                     # always, so the bot's memory and clock stay right
        action = self.policy(obs)
        move = self.bridge.move(action, s)
        if move is None:
            return None, None
        if self.wait > 0:                                   # the screen may not show the last play yet
            self.wait -= 1
            return None, move
        self.wait = self.cooldown
        self.bridge.note_play(action, s)                    # it will be tapped: remember it (spell aims)
        col = min(max(int(math.floor(move.tile[0])), 0), COLS - 1)
        row = min(max(int(math.floor(move.tile[1])), 0), ROWS - 1)
        return (move.hand_slot, (col, row)), move


def mouse_controller(cfg, w, h, region, crop, full_w, full_h, dry_run):
    """Taps by clicking a desktop window (iPhone Mirroring, scrcpy, an emulator window). Experimental."""
    from clashcv.policy import AdbController

    class Mouse(AdbController):
        def tap(self, x: int, y: int) -> None:
            self.log.append((x, y))
            if self.dry_run:
                return
            import pyautogui
            sx, sy = region[2] / full_w, region[3] / full_h     # frame pixels -> screen points (Retina is 2x)
            pyautogui.click(region[0] + (crop[0] + x) * sx, region[1] + (crop[1] + y) * sy)

    return Mouse(cfg, w, h, None, dry_run=dry_run)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="adb[:serial], screen:x,y,w,h, a video file or a folder of frames")
    ap.add_argument("--bot", required=True, help="trained bot folder, or a scripted bot name")
    ap.add_argument("--greedy", action="store_true",
                    help="always play the single most likely move (a clone then mostly waits); default: sample")
    ap.add_argument("--weights", nargs="*", default=[], help="clashvision detector weights")
    ap.add_argument("--cards", help="clashvision card classifier (cards.pt)")
    ap.add_argument("--ocr", action="store_true", help="read the clock (recommended: keeps the bot's clock right)")
    ap.add_argument("--config", help="clashvision ScreenConfig YAML (from `clashcv calibrate`)")
    ap.add_argument("--crop", help="x,y,w,h of the game inside the frame (default: auto)")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--tap", choices=("none", "adb", "mouse"), default="none", help="none = only print moves")
    ap.add_argument("--serial", help="adb device, e.g. 127.0.0.1:5555 for BlueStacks")
    ap.add_argument("--every", type=float, default=0.5, help="seconds between decisions (the bot trained on 0.5)")
    ap.add_argument("--max-minutes", type=float, default=6.5)
    ap.add_argument("--log", default=None, help="write every decision to this .jsonl file")
    a = ap.parse_args(argv)

    import cv2
    from clashcv.capture import is_live, open_source
    from clashcv.cli import _auto_crop, _perceiver
    from clashcv.config import ScreenConfig

    cfg = ScreenConfig.load(a.config)
    per = _perceiver(SimpleNamespace(weights=a.weights, cards=a.cards, ocr=a.ocr, conf=a.conf,
                                     imgsz=a.imgsz, device=a.device), cfg)
    if not a.weights or not a.cards:
        print("warning: without --weights and --cards the bot sees no units / no hand")
    player = Player(load_policy(a.bot, a.greedy))
    live = is_live(a.source)
    frames_per_decision = 1
    if not live and Path(a.source).is_file():
        fps = cv2.VideoCapture(a.source).get(cv2.CAP_PROP_FPS) or 30
        frames_per_decision = max(1, round(fps * a.every))
    log = open(a.log, "w") if a.log else None
    ctrl, crop_box, t0, last, n, plays = None, None, time.time(), -1e9, 0, 0
    print(f"bot {a.bot} | taps: {a.tap} | Ctrl+C to stop")
    try:
        for frame in open_source(a.source):
            full_h, full_w = frame.shape[:2]
            if n == 0:
                crop_box = tuple(map(int, a.crop.split(","))) if a.crop else _auto_crop(frame)
            if crop_box:
                x, y, w, h = crop_box
                frame = frame[y:y + h, x:x + w]
            if n == 0 and not a.config:
                print(f"screen {frame.shape[1]}x{frame.shape[0]} -> {cfg.apply_aspect(frame.shape[1], frame.shape[0])} "
                      "layout; run `python -m clashcv calibrate` and pass --config if taps land in the wrong place")
            gs, _, _ = per.step(frame)                       # every frame, so tracking stays continuous
            n += 1
            now = time.time()
            due = (now - last >= a.every) if live else (n % frames_per_decision == 0)
            if not due:
                continue
            last = now
            tap, move = player.decide(gs, frame)
            line = {"t": round(now - t0, 2), "clock": gs.time_left, "elixir": gs.elixir, "hand": gs.hand,
                    "units": len(gs.units), "move": None if move is None else
                    {"slot": move.hand_slot, "card": move.card, "tile": [round(v, 2) for v in move.tile]},
                    "tapped": tap is not None and a.tap != "none"}
            if log:
                log.write(json.dumps(line) + "\n")
            if tap is not None:
                plays += 1
                print(f"[{line['t']:7.1f}s] {move.card:12s} slot {tap[0]} -> tile {tap[1]}   "
                      f"(elixir {gs.elixir:.0f}, hand {gs.hand})")
                if a.tap != "none":
                    if ctrl is None:
                        fw, fh = frame.shape[1], frame.shape[0]
                        if a.tap == "adb":
                            from clashcv.policy import AdbController
                            ctrl = AdbController(cfg, fw, fh, a.serial)
                        else:
                            region = tuple(map(int, a.source[7:].split(",")))
                            ctrl = mouse_controller(cfg, fw, fh, region, crop_box or (0, 0), full_w, full_h, False)
                    ctrl.play(*tap)
            if now - t0 > a.max_minutes * 60:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if log:
            log.close()
    print(f"done: {n} frames, {plays} moves")
    print("names the bot could not use (report these):", dict(player.bridge.unknown) or "none")


if __name__ == "__main__":
    main()
