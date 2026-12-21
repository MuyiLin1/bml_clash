"""RoyaleGym game loop, paired rollout branches and checkpoint adapters."""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from royalegym import ladder, make_env

from .features import Encoder

HOG = [
    "HogRider",
    "Musketeer",
    "Cannon",
    "IceGolemite",
    "IceSpirits",
    "Skeletons",
    "Fireball",
    "Log",
]
DECKS = {
    "cycle": HOG,
    "giant": ["Giant", "Musketeer", "MiniPekka", "Minions", "Arrows", "Fireball", "Knight", "Bats"],
    "balloon": ["Balloon", "BabyDragon", "Knight", "Zap", "Arrows", "Bats", "Minions", "Cannon"],
    "barrel": [
        "GoblinBarrel",
        "Knight",
        "Princess",
        "GoblinGang",
        "IceSpirits",
        "Log",
        "Rocket",
        "InfernoTower",
    ],
}


class Player:
    def __init__(self, name):
        self.name = name
        self.script = dict(ladder()).get(name)
        if self.script is None:
            from royalelearn import Learner

            self.bot = Learner.load_policy(name)

    def __call__(self, obs, rng):
        if self.script is not None:
            return int(self.script.act(obs, obs["action_mask"], rng))
        self.bot._rng = rng
        return int(self.bot(obs))


@dataclass
class Turn:
    decision: object
    mirrored: object
    chosen: int
    probability: float
    tick: int
    snapshot: object = None
    reply_available: bool = False
    labels: tuple = ()


@dataclass
class Episode:
    turns: list
    outcome: float
    seed: int
    deck: str
    blue: bool
    boundaries: dict = field(default_factory=dict)
    demonstrations: list = field(default_factory=list)


def gate(decision, z, adjustment=0.0):
    """At zero residual this exactly recovers the original two probabilities."""
    if len(z) not in (2, 4, 8, 16):
        raise ValueError("Use 2, 4, 8 or 16 strategy coordinates")
    base = z[0 if decision.kind == "timing" else 1]
    offset = np.dot(decision.controls[: len(z) - 2], z[2:])
    return float(np.clip(base + 0.25 * offset + adjustment, 0.0, 1.0))


class Arena:
    def __init__(self, actor="push", clone="patient", field="defend", ruler="patient", decks=None):
        self.actor, self.clone = Player(actor), Player(clone)
        self.field, self.ruler = Player(field), Player(ruler)
        self.decks = (
            DECKS
            if not decks
            else {
                row["archetype"]: row["deck"]
                for row in json.loads(Path(decks).read_text())["field"]
            }
        )
        probe = make_env(deck=HOG)
        try:
            probe.reset(seed=0)
            if not self.decks:
                raise ValueError("Need at least one opponent deck")
            if probe.obs_builder.reveal.any_enabled:
                raise ValueError("Hidden information is enabled")
            self.encoder = Encoder(probe.obs_builder.cards)
            self.ticks = probe.decision_ticks
        finally:
            probe.close()

    def describe(self, action, observation):
        from .features import unpack

        if not action:
            return "Wait"
        slot, x, y = unpack(action)
        hand = observation["vector"][self.encoder.fields["own_hand_cards"]].reshape(4, -1)
        return f"{self.encoder.names[hand[slot].argmax()]} at ({x}, {y})"

    def play(
        self,
        deck,
        seed,
        blue,
        policy,
        final=False,
        capture=False,
        snapshot=None,
        forced=None,
        stop=None,
        continuation=None,
        keep=True,
        record=False,
        reply=None,
    ):
        """One episode or segment. Forced branches share all later random streams."""
        me, them = ("blue", "red") if blue else ("red", "blue")
        opponent = self.ruler if final else self.field
        decks = [HOG, self.decks[deck]]
        env = make_env(deck=decks if blue else decks[::-1])
        streams = np.random.SeedSequence(seed).spawn(4)
        ra, rc, ro, rg = map(np.random.default_rng, streams)
        turns = []
        boundaries = {}
        demos = []
        try:
            obs, _ = env.reset(seed=seed, options={"snapshot": snapshot} if snapshot else {})
            while env.agents:
                tick = env.battle_state.tick
                if capture and tick % 600 == 0:
                    # Save a public feature vector alongside the private simulator checkpoint.
                    boundaries[tick] = (env.snapshot(), self.encoder.encode(obs[me], 0, 0).state)
                if stop is not None and tick >= stop:
                    state = self.encoder.encode(obs[me], 0, 0).state
                    return Episode(turns, float(continuation(state)), seed, deck, blue)
                enemy = opponent(obs[them], ro)
                if reply is not None:
                    enemy, reply = reply, None
                    if not obs[them]["action_mask"][enemy]:
                        raise ValueError("Illegal opponent reply")
                if forced is not None:
                    action, forced = forced, None
                else:
                    a = self.actor(obs[me], ra)
                    b = self.clone(obs[me], rc)
                    action = a
                    if record:
                        state = self.encoder.encode(obs[me], a, b).state
                        slot = (b - 1) // 576
                        card = -1 if not b else env.battle_state.players[int(not blue)].hand[slot]
                        demos.append(
                            (state, np.packbits(obs[me]["action_mask"].astype(bool)), b, card)
                        )
                    if a != b:
                        d = self.encoder.encode(obs[me], a, b)
                        probability = policy(d)
                        use_clone = int(rg.random() < probability)
                        action = b if use_clone else a
                        if keep:
                            reflected = self.encoder.encode(obs[me], a, b, reflect=True)
                            turns.append(
                                Turn(
                                    d,
                                    reflected,
                                    use_clone,
                                    probability,
                                    tick,
                                    env.snapshot() if capture else None,
                                    bool(obs[them]["action_mask"][1:].any()) if capture else False,
                                    (self.describe(a, obs[me]), self.describe(b, obs[me]))
                                    if capture
                                    else (),
                                )
                            )
                if not obs[me]["action_mask"][action]:
                    raise ValueError("Illegal action in restored battle")
                obs, *_ = env.step({me: action, them: enemy})
            state = env.battle_state
            if not state.game_over:
                raise RuntimeError("Unexpected truncation")
            result = 0.5 if state.winner not in (0, 1) else float(state.winner == int(not blue))
            return Episode(turns, result, seed, deck, blue, boundaries, demos)
        finally:
            env.close()

    def branch(self, episode, turn, policy, repeats, seed):
        """Restore the same snapshot, change only the first play, then finish each game."""
        if turn.snapshot is None:
            raise ValueError("Capture snapshots before branching")
        results = []
        for i in range(repeats):
            pair = []
            for action in (turn.decision.actor, turn.decision.clone):
                game = self.play(
                    episode.deck,
                    seed + i,
                    episode.blue,
                    policy,
                    snapshot=turn.snapshot,
                    forced=action,
                    keep=False,
                )
                pair.append(game.outcome)
            results.append(pair)
        return np.array(results)

    def panel(self, policy, pairs, seed, final=False):
        """Rows are common seed blocks. Keep deck and seat detail for diagnosis."""
        return np.array(
            [
                [
                    [
                        self.play(deck, seed + k, blue, policy, final=final, keep=False).outcome
                        for blue in (True, False)
                    ]
                    for deck in self.decks
                ]
                for k in range(pairs)
            ]
        )
