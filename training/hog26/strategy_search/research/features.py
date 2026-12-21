"""Build increasing blocks from the default public RoyaleGym observation only."""

from dataclasses import dataclass

import numpy as np
from royalegym.obs import vector_offsets


def unpack(action):
    """Decode the 2305-action space in the acting player's frame."""
    if not 0 <= action <= 2304:
        raise ValueError("Only standard tile actions are supported")
    if action == 0:
        return -1, -1, -1
    slot, tile = divmod(int(action) - 1, 576)
    y, x = divmod(tile, 18)
    return slot, x, y


def mirror(action):
    slot, x, y = unpack(action)
    return 0 if slot < 0 else 1 + slot * 576 + y * 18 + (17 - x)


def disagreement(actor, clone):
    if actor == clone:
        return "agree"
    if not actor or not clone:
        return "timing"
    return "card" if unpack(actor)[0] != unpack(clone)[0] else "tile"


@dataclass
class Decision:
    state: np.ndarray
    inputs: np.ndarray
    kind: str
    controls: np.ndarray
    actor: int
    clone: int


class Encoder:
    """Use spatial pooling so a permutation of same-tile entities changes nothing."""

    def __init__(self, cards):
        self.n = len(cards)
        self.fields = vector_offsets(self.n)
        self.cards = np.array(
            [
                [
                    c.elixir / 10,
                    c.hitpoints / 5000,
                    float(c.flying),
                    c.count / 10,
                    float(c.card_kind == "SPELL"),
                    float(c.card_kind == "BUILDING"),
                ]
                for c in cards
            ]
        )
        self.names = [c.name for c in cards]
        self.ends = {}

    def deck(self, names):
        # Concatenate card presence with pooled mechanics. Ordering is irrelevant.
        mask = np.zeros(self.n)
        mask[[self.names.index(name) for name in names]] = 1
        return np.r_[mask, mask @ self.cards / max(1, mask.sum())]

    def encode(self, obs, actor, clone, reflect=False):
        """Pseudocode: summarize the board, then append both proposed actions."""
        vector, board = obs["vector"], obs["spatial"]
        if len(obs["action_mask"]) != 2305 or len(vector) != self.fields["elixir_rate"].stop:
            raise ValueError("Expected base RoyaleGym observation and four slots")
        if reflect:
            board = board[:, :, ::-1]
            actor, clone = mirror(actor), mirror(clone)

        def field(name):
            return vector[self.fields[name]]

        own, enemy = field("own_tower_hp"), field("enemy_tower_hp")
        if reflect:
            own, enemy = own[[0, 2, 1]], enemy[[0, 2, 1]]
        elixir = field("own_elixir")[0]
        advantage = elixir - field("enemy_elixir")[0]
        lead = own.mean() - enemy.mean()
        clock = field("clock")
        global_state = np.concatenate(
            [
                own,
                enemy,
                clock,
                field("elixir_rate"),
                field("crowns"),
                [elixir],
                field("own_hand_cost"),
            ]
        )

        # Four depth bands by two lanes, grouped into counts, health and statuses.
        cells = board.reshape(20, 4, 8, 2, 9).sum(axis=(2, 4))
        positions = cells[[0, 1, 2, 5, 6, 7]].flatten() / 5
        statuses = cells[[4, 9, 10, 11, 15, 16, 18, 19]].flatten() / 5
        seen = field("enemy_cards_seen")
        possible = field("enemy_possible_hand")
        hand = field("own_hand_cards").reshape(4, -1)[:, : self.n]
        revealed = seen @ self.cards / max(1, seen.sum())
        memory = np.r_[advantage, seen, possible, revealed, (hand @ self.cards).flatten()]
        friendly = cells[:3].sum(axis=0)
        hostile = cells[5:8].sum(axis=0)
        # Rows 0 through 15 are our half in either seat.
        pressure = (friendly - hostile).sum(axis=0) / 5
        danger = hostile[:2].sum() / 5
        strategy = np.r_[pressure, danger, lead, advantage * lead, (seen * possible).sum() / 8]
        blocks = {
            "globals": global_state,
            "position": positions,
            "status": statuses,
            "memory": memory,
            "strategic": strategy,
        }
        self.ends = dict(zip(blocks, np.cumsum([len(x) for x in blocks.values()]).tolist()))
        state = np.concatenate(list(blocks.values())).astype(np.float32)

        def move(action):
            slot, x, y = unpack(action)
            if slot < 0:
                return np.zeros(9)
            return np.r_[1, x / 17, y / 31, hand[slot] @ self.cards]

        kind = disagreement(actor, clone)
        a, b = move(actor), move(clone)
        indicators = [kind == name for name in ("timing", "card", "tile")]
        inputs = np.r_[state, indicators, a, b].astype(np.float32)
        # One feature per additional signed coordinate, in expansion order.
        controls = np.clip(
            [
                advantage,
                lead,
                *indicators,
                danger,
                pressure.sum(),
                1 - clock[0],
                elixir,
                b[3] - a[3],
                b[2] - a[2],
                pressure[0] - pressure[1],
                seen.sum() / 8,
                (possible * seen).sum() / 4,
            ],
            -1,
            1,
        )
        return Decision(state, inputs, kind, controls, actor, clone)
