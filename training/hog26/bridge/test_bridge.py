"""Test the CV -> bot bridge against the simulator itself.

Plays simulated games with scripted bots. At every decision it pretends a CV read the screen (built
from the simulator's true state, as clashvision would report it), runs that through the bridge, and
compares the bridge's bot input with the input the simulator gives the bot for the same moment.

usage: python test_bridge.py [GAMES] [--noisy] [--bot FOLDER [--greedy]]
  --bot:   a trained bot (e.g. ../runs/clone_1000) plays blue. At every decision it is asked twice, once
           with the simulator's own input and once with the bridge's, and the test counts how often it
           picks the same move. The bot samples its moves, as in training, with the same random draw for
           both inputs (--greedy: always its single most likely move; a clone then mostly waits).
           Needs royalelearn and torch (run it on the training machine).
  --noisy: also simulate CV mistakes (whole-number elixir, positions off by up to 0.4 tile, 10% of
           units missed, health bars read up to 5% off or missed 1 time in 5) to see how much the
           bot's input changes.
"""
from __future__ import annotations

import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cv_bridge import TOWER_KEYS, Bridge, CVFrame, CVUnit  # noqa: E402
from royalegym import ladder, make_env  # noqa: E402

DECK = ["HogRider", "Musketeer", "Cannon", "IceGolemite", "IceSpirits", "Skeletons", "Fireball", "Log"]
build_env = lambda: make_env(deck=DECK)  # noqa: E731
_SPELL_IDS: dict = {}
_SPELL_SEEN: set = set()


def perfect_cv(bridge: Bridge, s, rng=None, noisy=False) -> CVFrame:
    """What a perfect screen reader would report for state ``s`` (clashvision's names and frame)."""
    by_type = {ut: k for k, (card, ut) in bridge.unit_names.items() if ut}
    by_card = {}
    for k, (card, ut) in bridge.unit_names.items():
        by_card.setdefault(bridge.cards[card].card_id, k)
    card_kebab = {bridge.cards[v].card_id: k for k, v in bridge.card_names.items()}
    names = bridge.engine.unit_types()
    units = []
    for e in s.entities:
        if e.tower_slot >= 0:
            continue
        cls = by_type.get(names[e.unit_type]) if 0 <= getattr(e, "unit_type", -1) < len(names) else None
        cls = cls or by_card.get(e.card_id)
        if cls is None:
            continue
        tx, ty = bridge.to_tile(e.x, e.y)
        hp = e.hp / e.max_hp if 0 < e.hp < e.max_hp else None     # a bar shows once a unit is damaged
        if noisy:
            if rng.random() < 0.10:
                continue
            tx, ty = tx + rng.uniform(-0.4, 0.4), ty + rng.uniform(-0.4, 0.4)
            if hp is not None:                                      # bar read 5% off, or missed 1 time in 5
                hp = None if rng.random() < 0.2 else min(1.0, max(0.0, hp + rng.uniform(-0.05, 0.05)))
        units.append(CVUnit(cls, 0 if e.team == 0 else 1, (tx, ty), e.uid, hp))
    alive = {}                                              # a tracker: a spell keeps its id while it stays in view,
    for sp in s.spells:                                     # and one that reappears gets a new id
        cls = card_kebab.get(sp.card_id)
        if cls and bridge.card_by_id[sp.card_id].card_kind == "SPELL":   # a death blast is not a card play
            key = (sp.team, sp.card_id, sp.aim_x, sp.aim_y)
            sid = _SPELL_IDS.get(key) or (500000 + len(_SPELL_SEEN))
            _SPELL_SEEN.add(sid)
            alive[key] = sid
            units.append(CVUnit(cls, 0 if sp.team == 0 else 1, bridge.to_tile(sp.x, sp.y), sid))  # where it is now
    _SPELL_IDS.clear()
    _SPELL_IDS.update(alive)
    p = s.players[0]
    towers = {}
    for key, (team, slot) in TOWER_KEYS.items():
        towers[key] = s.players[team].tower_hp[slot] / s.players[team].tower_max_hp[slot]
    if s.overtime:
        left = (s.regular_ticks + s.overtime_ticks - s.tick) / 20
    else:
        left = (s.regular_ticks - s.tick) / 20
    elixir = p.elixir_milli / 1000
    return CVFrame(elixir=float(int(elixir)) if noisy else elixir,
                   hand=[card_kebab.get(c, "empty") for c in p.hand], next_card=card_kebab.get(p.next_card),
                   units=units, tower_hp=towers, time_left=left)


def run(games: int, noisy: bool, bot_path: str | None = None) -> None:
    rng = random.Random(0)
    env, bridge = build_env(), Bridge(build_env)
    layout = env.obs_builder.vector_offsets()
    channels = [n for n, _ in env.obs_builder.channels]
    vec_ok, chan_ok = defaultdict(list), defaultdict(list)
    mask_same, moves_same, moves_total, frames = [], 0, 0, 0
    bots = dict(ladder())
    bot, agree = None, defaultdict(int)
    if bot_path:
        from royalelearn import Learner
        # Sampled, as it was trained and tested: the bot draws its move from its probabilities. Both
        # inputs get the SAME random draw, so the two moves differ only if the probabilities do.
        bot = Learner.load_policy(bot_path, greedy="--greedy" in sys.argv)
    for g in range(games):
        obs, _ = env.reset(seed=g)
        bridge.reset()
        blue, red = bots["first-affordable"], bots["push"]
        nprng = np.random.default_rng(g)
        while env.agents:
            s = env.battle_state
            true = obs["blue"]
            mine, s2 = bridge.observe(perfect_cv(bridge, s, rng, noisy))
            frames += 1
            mask_same.append(float(np.mean(mine["action_mask"] == true["action_mask"])))
            for name, sl in layout.items():
                vec_ok[name].append(bool(np.allclose(mine["vector"][sl], true["vector"][sl], atol=0.02)))
            for i, name in enumerate(channels):
                chan_ok[name].append(float(np.mean(np.abs(mine["spatial"][i] - true["spatial"][i]) < 0.05)))
            legal = np.flatnonzero(true["action_mask"])
            for a in rng.sample(list(legal), min(5, len(legal))):
                if a == env.action_parser.noop():
                    continue
                cmd = env.action_parser.parse(int(a), s, 0)
                mv = bridge.move(int(a), s2)
                if cmd is None or mv is None:
                    continue
                moves_total += 1
                tx, ty = bridge.to_tile(cmd.x, cmd.y)
                moves_same += int(mv.hand_slot == cmd.hand_slot and abs(mv.tile[0] - tx) < 1e-6 and abs(mv.tile[1] - ty) < 1e-6)
            if bot is not None:
                draw = bot._rng.bit_generator.state
                a_true = int(bot(true))
                bot._rng.bit_generator.state = draw                  # same random draw for the bridge's input
                a_mine = int(bot(mine))
                bot._rng.bit_generator.state = draw
                noop = env.action_parser.noop()
                agree["decisions"] += 1
                agree["same move"] += a_true == a_mine
                agree["same play-or-wait"] += (a_true == noop) == (a_mine == noop)
                if a_true != noop and a_mine != noop:
                    agree["both play"] += 1
                    c1, c2 = env.action_parser.parse(a_true, s, 0), env.action_parser.parse(a_mine, s, 0)
                    if c1 is not None and c2 is not None:
                        agree["same card"] += c1.hand_slot == c2.hand_slot
                        d = ((c1.x - c2.x) ** 2 + (c1.y - c2.y) ** 2) ** 0.5 / bridge.sub
                        agree["same card, within 1 tile"] += c1.hand_slot == c2.hand_slot and d <= 1.0
            acts = {"blue": int(bot(true)) if bot is not None else int(blue.act(true, true["action_mask"], nprng)),
                    "red": int(red.act(obs["red"], obs["red"]["action_mask"], nprng))}
            bridge.note_play(acts["blue"], s2)                  # the move really made, as live play reports it
            obs, *_ = env.step(acts)
    print(f"{'NOISY' if noisy else 'PERFECT'} CV, {games} games, {frames} frames")
    print(f"  legal-move mask identical on {100 * np.mean(mask_same):.2f}% of moves")
    print(f"  moves decoded to the same hand slot and tile: {moves_same}/{moves_total}")
    print("  board maps (share of the 32x18 cells that match):")
    for name in channels:
        print(f"    {name:22s} {100 * np.mean(chan_ok[name]):6.2f}%")
    print("  vector sections (share of frames that match):")
    for name in layout:
        print(f"    {name:22s} {100 * np.mean(vec_ok[name]):6.2f}%")
    print("  names the bridge could not place:", dict(bridge.unknown) or "none")
    if bot is not None:
        n = agree["decisions"]
        print(f"  TRAINED BOT ({bot_path}), {n} decisions:")
        print(f"    same exact move:            {100 * agree['same move'] / n:6.2f}%")
        print(f"    same choice to play or wait:{100 * agree['same play-or-wait'] / n:6.2f}%")
        b = max(agree["both play"], 1)
        print(f"    when both play, same card:  {100 * agree['same card'] / b:6.2f}%  ({agree['both play']} plays)")
        print(f"    ... and within 1 tile:      {100 * agree['same card, within 1 tile'] / b:6.2f}%")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 2
    bot_path = sys.argv[sys.argv.index("--bot") + 1] if "--bot" in sys.argv else None
    run(n, "--noisy" in sys.argv, bot_path)
