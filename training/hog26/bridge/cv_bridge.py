"""CV -> bot bridge: turn what the screen reader sees into the input our bot was trained on, and turn the
bot's answer back into "tap hand slot N, then tap tile (x, y)".

    screen frame --(clashvision)--> CVFrame --(Bridge.observe)--> obs --(bot)--> action
    action --(Bridge.move)--> Move(hand_slot, tile) --(clashvision AdbController / taps)--> phone

How: RoyaleGym builds the bot's input from the simulator's BattleState with its own obs builder. The
bridge builds a BattleState from a CVFrame and hands it to that SAME builder (and the same action
parser for legal moves), so the bot's input can never drift from what it was trained on.

Coordinates: clashvision tiles have (0, 0) at the top-left of the screen (enemy side), y growing down.
The engine has blue's king at the bottom (small y), y growing up, 18000 subtiles a tile. We always play
blue (team 0): engine x = tile x, engine y = 32 - tile y.

What the screen cannot tell us, and what the bridge does instead (see README.md):
  * unit hitpoints: read from health bars when the screen frame is passed in (unit_hp.py); a unit with
    no bar is at full health. Buildings with no bar read: worked out from how long they have been on
    the board (they lose health in a straight line over their lifetime).
  * spells: put on the bot's spell layers where they are; our own spells also get their aim point,
    remembered from where the bot cast them (note_play).
  * the enemy's hand: never shown. The bridge counts an enemy play when a new enemy unit or spell
    appears (new track id), so the bot's memory of the enemy (cards seen, elixir left) still works.
  * elixir: the screen shows whole numbers; the fraction is estimated from when it last went up.
  * spells in flight and deploy timers: not shown.
  * the clock in overtime: inferred when the timer jumps back up after reaching 0.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import msgspec
from royalegym.protocol import (EMPTY_CARD, BattleState, DeployCommand, DeployStatus, EntityKind, EntityState,
                                 SpellMotion, SpellState)

HERE = Path(__file__).resolve().parent
ROWS = 32
TEAM = 0                                   # we are blue
REGULATION_S, OVERTIME_S = 180, 120        # measured on RoyaleSim: 3600 + 2400 ticks at 20 a second
TOWER_KEYS = {                             # clashvision tower bar name -> (team, TowerSlot in the owner's frame)
    "ally_king": (0, 0), "ally_left": (0, 1), "ally_right": (0, 2),
    "enemy_king": (1, 0), "enemy_right": (1, 1), "enemy_left": (1, 2),   # the enemy's left is our right
}
TOWER_CLASSES = {"king-tower", "queen-tower", "cannoneer-tower", "dagger-duchess-tower"}
SPAWNED = {"golemite", "lava-pup", "phoenix-egg", "phoenix-small", "elixir-golem-mid", "elixir-golem-small",
           "goblin-ball", "bomb", "axe", "dirt"}         # appear from other units, never played from a hand
UNIT_OVERRIDES = {                         # clashvision class -> (engine card, engine unit type)
    "golemite": ("Golem", "Golemite"), "lava-pup": ("LavaHound", "LavaPups"),
    "rascal-boy": ("Rascals", "RascalBoy"), "rascal-girl": ("Rascals", "RascalGirl"),
    "skeleton-evolution": ("Skeletons", "Skeleton_EV1"), "bat-evolution": ("Bats", "Bat_EV1"),
    "archer-evolution": ("Archer", "Archer_EV1"), "barbarian-evolution": ("Barbarians", "Barbarian_EV1"),
    "wall-breaker-evolution": ("Wallbreakers", "Wallbreaker"), "royal-recruit-evolution": ("RoyalRecruits", "Recruit_EV1"),
    "hog": ("RamRider", "Ram"),
}


# --------------------------------------------------------------------------------------------- input
@dataclass
class CVUnit:
    cls: str                               # clashvision class name without the side digit, e.g. "hog-rider"
    side: int                              # 0 ally, 1 enemy, -1 unknown
    tile: tuple[float, float]              # clashvision tile (x right, y DOWN from the enemy side)
    track_id: int = -1
    hp: Optional[float] = None             # health fraction from its health bar (unit_hp.py); None = no bar seen


@dataclass
class CVFrame:
    """One frame as the screen reader saw it (clashvision's GameState, or anything shaped like it)."""
    elixir: float
    hand: list[str]                        # 4 card names, "empty" while one cycles in
    units: list[CVUnit] = field(default_factory=list)
    tower_hp: dict[str, Optional[float]] = field(default_factory=dict)   # fraction, None = bar not shown
    time_left: Optional[float] = None      # seconds on the clock
    next_card: Optional[str] = None

    @classmethod
    def from_clashcv(cls, gs: Any, frame: Any = None) -> "CVFrame":
        """From clashvision's perception.sar.GameState. Pass the screen ``frame`` too to read health bars."""
        hp = {}
        if frame is not None:
            from unit_hp import unit_hp
            hp = unit_hp(frame, gs.units)
        return cls(elixir=float(gs.elixir), hand=list(gs.hand), time_left=gs.time_left, next_card=gs.next_card,
                   tower_hp=dict(gs.tower_hp),
                   units=[CVUnit(u.cls, int(u.side), (float(u.tile[0]), float(u.tile[1])), int(u.track_id),
                                 hp.get(int(u.track_id)))
                          for u in gs.units])


@dataclass
class Move:
    hand_slot: int                         # 0-3, left to right on screen
    card: str                              # engine card name
    tile: tuple[float, float]              # clashvision tile to tap (x right, y down)


SCREEN_ONLY = {"bar", "bar-level", "skeleton-king-bar", "tower-bar", "king-tower-bar", "dagger-duchess-tower-bar",
               "clock", "emote", "text", "elixir", "selected", "evolution-symbol", "ice-spirit-evolution-symbol"}
CAST_MEMORY = 100     # ticks (5 s) a cast of ours is remembered, to give its spell on screen an aim
DECAY_DELAY = 10      # ticks after a building appears before it starts losing health (measured in RoyaleSim)


def _card_rows() -> list[dict]:
    """Every card row in RoyaleSim's own card data (name, lifetime, projectiles, ...)."""
    try:
        import royalesim
        data = json.loads((Path(royalesim.__file__).parent / "data/derived/cards.json").read_text())
    except Exception:
        return []
    rows: list[dict] = []

    def walk(v):
        if isinstance(v, dict):
            if isinstance(v.get("name"), str) and "elixir" in v:
                rows.append(v)
            for w in v.values():
                walk(w)
        elif isinstance(v, list):
            for w in v:
                walk(w)
    walk(data)
    return rows


def _roll_tiles() -> dict[str, float]:
    """How far a rolling spell rolls (The Log 10.1 tiles), by card name. Its aim is the roll's end."""
    out: dict[str, float] = {}
    for r in _card_rows():
        roll = ((r.get("projectile") or {}).get("spawn_projectile") or {}).get("projectile_range_milli")
        if r.get("kind") == "spell" and roll:
            out.setdefault(r["name"], roll / 1000)
    return out


def _lifetimes() -> dict[str, int]:
    """Building lifetimes in ticks, by card name, from RoyaleSim's own card data."""
    try:
        import royalesim
        data = json.loads((Path(royalesim.__file__).parent / "data/derived/cards.json").read_text())
    except Exception:
        return {}
    out: dict[str, int] = {}

    def walk(v):
        if isinstance(v, dict):
            if isinstance(v.get("name"), str) and v.get("lifetime_ms"):
                out.setdefault(v["name"], int(v["lifetime_ms"]) // 50)
            for w in v.values():
                walk(w)
        elif isinstance(v, list):
            for w in v:
                walk(w)
    walk(data)
    return out


class PlacementJudge:
    """Stands in for the engine when the action parser asks "would this tap land?".

    For a troop tapped on an own tower or building, RoyaleGym asks the engine's CURRENT battle. The
    bridge's engine never plays: it stays at the start of a match, where every deploy is TOO_EARLY and
    its hand holds other cards. So the question is asked about placement only: with an engine hand slot
    whose card is placed the same way, and with time, elixir and hand answers counted as yes (the mask
    already handles those itself).
    """
    NOT_PLACEMENT = {DeployStatus.TOO_EARLY, DeployStatus.NOT_ENOUGH_ELIXIR, DeployStatus.EMPTY_SLOT,
                     DeployStatus.GAME_OVER}

    def __init__(self, engine, card_by_id, current_hand):
        self.engine, self.card_by_id, self.current_hand = engine, card_by_id, current_hand
        own = engine.state().players
        self.engine_hand = {t: list(own[t].hand) for t in (0, 1)}

    def _kind(self, card_id):
        c = self.card_by_id.get(card_id)
        return None if c is None else (c.placement, c.card_kind)

    def check_deploy(self, cmd: DeployCommand) -> int:
        want = self._kind(self.current_hand(cmd.team, cmd.hand_slot))
        slot = next((i for i, c in enumerate(self.engine_hand[cmd.team]) if self._kind(c) == want), cmd.hand_slot)
        status = self.engine.check_deploy(DeployCommand(cmd.team, slot, cmd.x, cmd.y))
        return DeployStatus.OK if status in self.NOT_PLACEMENT else status

    def __getattr__(self, name):
        return getattr(self.engine, name)


# --------------------------------------------------------------------------------------------- bridge
class Bridge:
    def __init__(self, build_env: Callable[[], Any]):
        self.env = build_env()
        self.env.reset(seed=0)
        self.engine = self.env.engine
        self.sub = self.engine.arena().subtile
        self.builder, self.parser = self.env.obs_builder, self.env.action_parser
        t0 = self.env.battle_state                              # the enemy's hand is never seen: hide it from the start
        foe = msgspec.structs.replace(t0.players[1 - TEAM], hand=[EMPTY_CARD] * 4, next_card=EMPTY_CARD, hand_costs=[0] * 4)
        players = [t0.players[0], foe] if TEAM == 0 else [foe, t0.players[1]]
        self.template: BattleState = msgspec.structs.replace(t0, players=players)
        self.decision_ticks = self.env.decision_ticks
        self.cards = {c.name: c for c in self.engine.cards()}
        self.card_by_id = {c.card_id: c for c in self.engine.cards()}
        self.unit_type = {n: i for i, n in enumerate(self.engine.unit_types())}
        names = json.loads((HERE / "replay_cards.json").read_text(encoding="utf-8"))   # kebab card -> engine card
        self.card_names = {k: v for k, v in names.items() if v in self.cards}
        self.unit_names = self._unit_table(names, json.loads((HERE / "katacr_classes.json").read_text()))
        self.towers = {(e.team, e.tower_slot): e for e in self.template.entities if e.tower_slot >= 0}
        self.unknown: Counter = Counter()  # names the bridge could not place, for the log
        self.lifetimes = _lifetimes()                          # building lifetimes, for their health
        self.roll_tiles = _roll_tiles()                        # rolling spells' roll lengths, for their aim
        self._state: BattleState | None = None
        if getattr(self.parser, "_judge", None) is not None:
            self.parser._judge = PlacementJudge(
                self.engine, self.card_by_id,
                lambda team, slot: self._state.players[team].hand[slot] if self._state and slot < 4 else EMPTY_CARD)
        self.reset()

    def _unit_table(self, cards: dict, classes: list) -> dict:
        camel = lambda k: "".join(p.capitalize() for p in k.split("-"))   # noqa: E731
        table = {}
        for k in classes:
            if k in UNIT_OVERRIDES:
                table[k] = UNIT_OVERRIDES[k]
                continue
            card = cards.get(k) or cards.get(k + "s") or cards.get(k.replace("-evolution", ""))
            card = card if card in self.cards else None
            ut = next((c for c in (camel(k), card, (card or "") + "s", (card or "")[:-1]) if c and c in self.unit_type), None)
            if card:
                table[k] = (card, ut)
        return table

    # -- match bookkeeping -------------------------------------------------------------------------
    def reset(self) -> None:
        """Call at the start of every match: clears the bot's memory of the enemy's plays."""
        self.builder.reset(self.template)
        self.tower_hp = {k: e.max_hp for k, e in self.towers.items()}
        self.tick, self.overtime, self.prev_clock = 0, False, None
        self.uids: dict[int, int] = {}
        self.enemy_tracks: set[int] = set()                    # enemy track ids already counted
        self.enemy_last_play: dict[int, int] = {}              # card id -> tick it was last counted
        self.started = False
        self.first_seen: dict[int, int] = {}                   # track id -> tick it first appeared
        self.own_casts: list[tuple[int, int, int, int]] = []  # our spells: (card id, aim x, aim y, tick)
        self._now = 0
        self.elixir_seen, self.elixir_up_tick = None, 0        # for the elixir fraction estimate
        self.elixir_fractions = False                          # True once the reader has shown a fraction

    def _tick(self, time_left: Optional[float]) -> int:
        if time_left is None:                                  # no clock reading: assume one decision passed
            return self.tick + self.decision_ticks
        if self.prev_clock is not None and self.prev_clock <= 3 and time_left > 60:
            self.overtime = True                               # clock ran out, then restarted: overtime
        self.prev_clock = time_left
        total = REGULATION_S + (OVERTIME_S if self.overtime else 0)
        return max(self.tick, int(round((total - time_left) * 20)))

    def _elixir_milli(self, elixir: float, tick: int) -> int:
        """The screen shows whole elixir only. When it does, add the fraction: elixir fills at a steady
        rate (one every 56 ticks, twice or three times as fast later), so the time since the whole number
        last went up says how far the next one has filled. A play does not reset the filling."""
        if elixir != int(elixir):                             # the reader gives fractions: use them as they are
            self.elixir_fractions = True
        if self.elixir_fractions or elixir >= 10:
            return int(round(elixir * 1000))
        if self.elixir_seen is None:
            self.elixir_up_tick = tick
        elif elixir > self.elixir_seen:                       # it went up somewhere since the last frame
            self.elixir_up_tick = (self.tick + tick) // 2 if tick > self.tick else tick
        self.elixir_seen = elixir
        period = 56 / self._elixir_rate(tick)
        frac = ((tick - self.elixir_up_tick) % period) / period
        return int(round((elixir + min(frac, 0.99)) * 1000))

    @staticmethod
    def _elixir_rate(tick: int) -> int:                        # measured on RoyaleSim
        return 1 if tick < 2400 else 2 if tick < 4800 else 3

    # -- coordinates -------------------------------------------------------------------------------
    def to_engine(self, tx: float, ty: float) -> tuple[int, int]:
        return int(round(tx * self.sub)), int(round((ROWS - ty) * self.sub))

    def to_tile(self, x: int, y: int) -> tuple[float, float]:
        return x / self.sub, ROWS - y / self.sub

    def card_id(self, name: Optional[str]) -> int:
        if not name or name == "empty":
            return EMPTY_CARD
        engine_name = self.card_names.get(name) or (name if name in self.cards else None)
        if engine_name is None:
            self.unknown[f"card:{name}"] += 1
            return EMPTY_CARD
        return self.cards[engine_name].card_id

    # -- CV -> engine state ------------------------------------------------------------------------
    def state(self, f: CVFrame, tick: int, enemy_hand: list[int] = ()) -> BattleState:
        """The engine state for this frame. ``enemy_hand``: see ``observe``."""
        t = self.template
        self._now = tick
        for key, frac in f.tower_hp.items():
            if key in TOWER_KEYS and frac is not None:
                k = TOWER_KEYS[key]
                self.tower_hp[k] = int(round(max(0.0, min(1.0, frac)) * self.towers[k].max_hp))
        entities = [msgspec.structs.replace(e, hp=self.tower_hp[k]) for k, e in self.towers.items() if self.tower_hp[k] > 0]
        spells = []
        for u in f.units:
            e = self._entity(u)
            if e is not None:
                entities.append(e)
            sp = self._spell(u)
            if sp is not None:
                spells.append(sp)
        players = []
        for team in (0, 1):
            p = t.players[team]
            hp = [self.tower_hp[(team, s)] for s in range(3)]
            enemy_down = [self.tower_hp[(1 - team, s)] == 0 for s in range(3)]
            crowns = 3 if enemy_down[0] else sum(enemy_down[1:])
            king_active = hp[0] < self.towers[(team, 0)].max_hp or hp[1] == 0 or hp[2] == 0
            if team == TEAM:
                hand = [self.card_id(c) for c in (list(f.hand) + ["empty"] * 4)[:4]]
                costs = [self.card_by_id[c].elixir if c != EMPTY_CARD else 0 for c in hand]
                p = msgspec.structs.replace(p, elixir_milli=self.elixir_now, hand=hand,
                                            hand_costs=costs or p.hand_costs, next_card=self.card_id(f.next_card))
            else:                                              # the enemy's hand is never seen
                hand = (list(enemy_hand) + [EMPTY_CARD] * 4)[:4]
                p = msgspec.structs.replace(p, hand=hand, next_card=EMPTY_CARD,
                                            hand_costs=[self.card_by_id[c].elixir if c != EMPTY_CARD else 0 for c in hand])
            players.append(msgspec.structs.replace(p, tower_hp=hp, crowns=crowns, king_active=king_active))
        return msgspec.structs.replace(t, tick=tick, elixir_rate=self._elixir_rate(tick), overtime=self.overtime,
                                       players=players, entities=entities, spells=spells, projectiles=[],
                                       game_over=False)

    def _spell(self, u: CVUnit) -> Optional[SpellState]:
        """A spell on screen (Fireball in flight, The Log rolling, ...) for the bot's spell layers.

        The layers mark where each spell is now and, for our own spells, where it is aimed. The screen
        shows only where it is; the aim comes from remembering where the bot cast it (``note_play``).
        An enemy spell's aim is not in the bot's input, so it is set to where the spell is.
        """
        names = self.unit_names.get(u.cls)
        if names is None or self.cards[names[0]].card_kind != "SPELL":
            return None
        card = self.cards[names[0]]
        side = u.side if u.side in (0, 1) else (0 if u.tile[1] >= ROWS / 2 else 1)
        team = TEAM if side == 0 else 1 - TEAM
        x, y = self.to_engine(*u.tile)
        ax, ay = x, y
        if team == TEAM:
            recent = [c for c in self.own_casts if c[0] == card.card_id and self._now - c[3] <= CAST_MEMORY]
            if recent:
                ax, ay = recent[-1][1], recent[-1][2]
        return SpellState(team=team, card_id=card.card_id, motion=int(SpellMotion.FLIGHT), x=x, y=y,
                          aim_x=ax, aim_y=ay, delay_ticks=0, travelled=0, length=0, hits=0)

    def note_play(self, action: int, s: BattleState) -> None:
        """Tell the bridge a move was really made (tapped). It remembers where our spells were aimed."""
        if int(action) == self.parser.noop():
            return
        cmd = self.parser.parse(int(action), s, TEAM)
        if cmd is None or cmd.hand_slot >= 4:
            return
        card = self.card_by_id.get(s.players[TEAM].hand[cmd.hand_slot])
        if card is None or card.card_kind != "SPELL":
            return
        ay = cmd.y
        if card.name in self.roll_tiles:                      # a rolling spell aims at the end of its roll
            ay = min(cmd.y + int(round(self.roll_tiles[card.name] * self.sub)), ROWS * self.sub)
        self.own_casts = [c for c in self.own_casts if s.tick - c[3] <= CAST_MEMORY] + [(card.card_id, cmd.x, ay, s.tick)]

    def _entity(self, u: CVUnit) -> Optional[EntityState]:
        if u.cls in TOWER_CLASSES:
            return None
        names = self.unit_names.get(u.cls)
        if names is None:
            if u.cls not in SCREEN_ONLY:
                self.unknown[f"unit:{u.cls}"] += 1
            return None
        card = self.cards[names[0]]
        if card.card_kind == "SPELL":                        # spells go in the spell list (_spell)
            return None
        side = u.side if u.side in (0, 1) else (0 if u.tile[1] >= ROWS / 2 else 1)
        if u.track_id >= 0:
            uid = self.uids.setdefault(u.track_id, 1000 + len(self.uids))
        else:
            uid = 100000 + len(self.uids) + int(u.tile[0] * 100 + u.tile[1])
        x, y = self.to_engine(*u.tile)
        kind = EntityKind.BUILDING if card.card_kind == "BUILDING" else EntityKind.TROOP
        footprint = None
        if kind == EntityKind.BUILDING and card.footprint_tiles:
            n = int(card.footprint_tiles)                    # n x n tiles, like the towers' boxes
            snap = (lambda v: (int(v // self.sub) + 0.5) * self.sub) if n % 2 else (lambda v: round(v / self.sub) * self.sub)
            x, y, half = int(snap(x)), int(snap(y)), n * self.sub // 2
            footprint = (x - half, y - half, x + half, y + half)
        hp = card.hitpoints                                    # no health bar seen: full health
        life = self.lifetimes.get(card.name) if kind == EntityKind.BUILDING else None
        if u.hp is not None:                                   # read from its health bar
            hp = max(1, int(round(card.hitpoints * min(max(u.hp, 0.0), 1.0))))
        elif life and u.track_id in self.first_seen:           # buildings lose health steadily over their lifetime
            age = max(0, self._now - self.first_seen[u.track_id] - DECAY_DELAY)
            hp = max(1, int(round(card.hitpoints * (1 - age / life))))
        return EntityState(uid=uid, team=TEAM if side == 0 else 1 - TEAM, kind=int(kind), card_id=card.card_id,
                           tower_slot=-1, x=x, y=y, hp=hp, max_hp=card.hitpoints, radius=card.radius,
                           flying=card.flying, deploy_ticks=0, level=11, footprint=footprint,
                           unit_type=self.unit_type.get(names[1], -1) if names[1] else -1)

    # -- the two calls a player loop needs ---------------------------------------------------------
    def _enemy_plays(self, f: CVFrame, tick: int) -> list[int]:
        """Cards the enemy just played: enemy units or spells with a track id not seen before.
        A card with several units (Skeletons, Goblins) counts once: the same card again within
        2 s is the same play. Units a building or a death spawns are not plays (SPAWNED)."""
        plays = []
        for u in f.units:
            if u.track_id < 0 or u.cls in TOWER_CLASSES or u.cls in SPAWNED:
                continue
            side = u.side if u.side in (0, 1) else (0 if u.tile[1] >= ROWS / 2 else 1)
            if side != 1 or u.track_id in self.enemy_tracks:
                continue
            self.enemy_tracks.add(u.track_id)
            names = self.unit_names.get(u.cls)
            if names is None:
                continue
            card = self.cards[names[0]].card_id
            if tick - self.enemy_last_play.get(card, -10**9) < 40 or card in plays:
                continue
            self.enemy_last_play[card] = tick
            plays.append(card)
        return plays

    def observe(self, f: CVFrame) -> tuple[dict, BattleState]:
        """The bot's input for this frame, built exactly as the training environment builds it.

        The bot remembers the enemy's plays (cards seen, elixir they must have left). RoyaleGym reads
        a play from a card leaving the enemy's hand between two states, and the screen never shows
        that hand. So the bridge keeps the enemy's hand empty, and when the screen shows a new enemy
        card it first builds a state one tick earlier with that card in the enemy's hand: the next
        state shows it gone, which RoyaleGym counts as exactly that play.
        """
        tick = self._tick(f.time_left)
        tick = max(tick, self.tick + 2) if self.started else tick
        for u in f.units:
            if u.track_id >= 0:
                self.first_seen.setdefault(u.track_id, tick)
        plays = self._enemy_plays(f, tick)
        self.elixir_now = self._elixir_milli(f.elixir, tick)
        if plays and self.started:                             # dated just after the last frame, as the env dates it
            before = self.state(f, self.tick + 1, enemy_hand=plays)
            self.builder.build(before, TEAM, self.parser.action_mask(before, TEAM))
        s = self.state(f, tick)
        if not self.started:                                   # start the memory from this match's first frame
            self.builder.reset(s)
        self.tick, self.started = tick, True
        self._state = s
        mask = self.parser.action_mask(s, TEAM)
        return self.builder.build(s, TEAM, mask), s

    def move(self, action: int, s: BattleState) -> Optional[Move]:
        """The bot's action as a screen move, or None for "wait"."""
        if int(action) == self.parser.noop():
            return None
        cmd = self.parser.parse(int(action), s, TEAM)
        if cmd is None:
            return None
        card = self.card_by_id.get(s.players[TEAM].hand[cmd.hand_slot])
        return Move(cmd.hand_slot, card.name if card else "?", self.to_tile(cmd.x, cmd.y))
