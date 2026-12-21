"""Imitate a reference policy one decision at a time with three masked heads."""

from collections import Counter, defaultdict

import numpy as np
import torch
from torch import nn

from .features import unpack
from .learning import tensor


class FactoredActor(nn.Module):
    """Compute P(wait), P(slot | play) and P(tile | slot, play) using a shared code."""

    def __init__(self, width):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(width, 32), nn.Tanh())
        self.when = nn.Linear(32, 2)
        self.card = nn.Linear(32, 4)
        self.tile = nn.Linear(32, 2304)

    def forward(self, states, masks):
        hidden = self.encoder(states)
        tiles = masks[:, 1:].reshape(-1, 4, 576)
        slots = tiles.any(2)
        timing = torch.stack([masks[:, 0], slots.any(1)], 1)

        def normalize(logits, legal):
            # A completely unavailable slot gets zero mass from its parent.
            return logits.masked_fill(~legal, -1.0e9).log_softmax(-1)

        when = normalize(self.when(hidden), timing)
        card = normalize(self.card(hidden), slots)
        tile = normalize(self.tile(hidden).reshape(-1, 4, 576), tiles)
        plays = when[:, 1:] + card
        return torch.cat([when[:, :1], (plays[:, :, None] + tile).flatten(1)], dim=1)


def imitate(training, validation, epochs=12):
    """Fit on reference actions including waits. Hold out complete battles."""

    def stack(episodes):
        rows = [row for game in episodes for row in game.demonstrations]
        states, packed, actions, _ = zip(*rows)
        masks = np.unpackbits(np.stack(packed), axis=1, count=2305)
        return tensor(states), torch.from_numpy(masks).bool(), torch.tensor(actions)

    states, masks, actions = stack(training)
    model = FactoredActor(states.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.004)
    for _ in range(epochs):
        for ids in torch.randperm(len(actions)).split(128):
            loss = nn.functional.nll_loss(model(states[ids], masks[ids]), actions[ids])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    # Check how many actual held-out plays a ten-tile shortlist would discard.
    histogram = defaultdict(Counter)
    for game in training:
        for _, _, action, card in game.demonstrations:
            if action:
                histogram[card][unpack(action)[1:]] += 1
    hits = [
        unpack(action)[1:] in dict(histogram[card].most_common(10))
        for game in validation
        for _, _, action, card in game.demonstrations
        if action
    ]

    with torch.no_grad():
        states, masks, actions = stack(validation)
        prediction = model(states, masks)
        rows = torch.arange(len(actions))
        played = actions > 0
        correct_slot = (actions[played] - 1) // 576
        slot_logs = prediction[:, 1:].reshape(-1, 4, 576).logsumexp(2)
        play_log = slot_logs.logsumexp(1)
        chosen_slot = slot_logs[played, correct_slot]
        report = {
            "timing_nll": float(-torch.where(played, play_log, prediction[:, 0]).mean()),
            "card_nll": float((play_log[played] - chosen_slot).mean()) if hits else None,
            "tile_nll": float((chosen_slot - prediction[rows[played], actions[played]]).mean())
            if hits
            else None,
            "top10_tile_coverage": float(np.mean(hits)) if hits else None,
            "validation_plays": len(hits),
        }
    return model, report
