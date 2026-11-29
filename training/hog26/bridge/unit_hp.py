"""Troop and building health, read from the health bars clashvision detects.

clashvision's detector finds health bars (classes ``bar``, and ``bar-level`` for a bar with the level
badge on its left) but does not say whose bar it is or how full it is. Here each bar is matched to the
unit just below it (same side, bar centred over the unit, bar bottom near the unit's top), and its fill
is measured with clashvision's own tower-bar reader (``fill_fraction``: blue for ours, red for theirs,
the filled part runs from the left).

A unit with no bar found is left out of the result, and the bridge then treats it as full health (in
Clash Royale a troop's bar shows once it has taken damage).

NOT YET CHECKED ON REAL SCREENSHOTS: the colours are the ones clashvision uses for tower bars, and the
matching was tested on drawn test images only (test_unit_hp.py).
"""
from __future__ import annotations

from typing import Iterable

import numpy as np

BAR_CLASSES = {"bar", "bar-level", "skeleton-king-bar"}
# Detections that are not bodies with a health bar of their own.
NOT_BODIES = BAR_CLASSES | {
    "king-tower", "queen-tower", "cannoneer-tower", "dagger-duchess-tower", "tower-bar", "king-tower-bar",
    "dagger-duchess-tower-bar", "clock", "emote", "text", "elixir", "selected", "evolution-symbol",
    "ice-spirit-evolution-symbol", "skeleton-king-skill", "tesla-evolution-shock",
    "fireball", "the-log", "arrows", "zap", "zap-evolution", "goblin-barrel", "rocket", "poison",
    "earthquake", "freeze", "rage", "tornado", "lightning", "graveyard", "barbarian-barrel",
    "giant-snowball", "royal-delivery", "clone", "mirror", "dirt", "bomb", "axe", "goblin-ball",
}
MATCH_LIMIT = 0.8   # how far a bar may be from a unit's head, in unit widths + unit heights


def bar_fill(frame: np.ndarray, xyxy, badge: bool = False) -> float | None:
    """How full one health bar is (0-1), or None if no bar colour is visible in the box."""
    from clashcv.perception.gauges import _HP_BLUE, _HP_RED1, _HP_RED2, fill_fraction
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = (int(round(v)) for v in xyxy)
    x0, x1 = max(0, x0), min(w, x1)
    y0, y1 = max(0, y0), min(h, y1)
    if badge:                                   # skip the square level badge at the bar's left end
        x0 = min(x1, x0 + (y1 - y0))
    if x1 - x0 < 3 or y1 - y0 < 1:
        return None
    return fill_fraction(frame[y0:y1, x0:x1], [_HP_BLUE, _HP_RED1, _HP_RED2])


def unit_hp(frame: np.ndarray, units: Iterable) -> dict[int, float]:
    """track id -> health fraction, for every unit whose health bar was found and read.

    ``units``: clashvision Units (need ``cls``, ``side``, ``xyxy``, ``track_id``), bars included.
    """
    units = list(units)
    bars = [u for u in units if u.cls in BAR_CLASSES]
    bodies = [u for u in units if u.cls not in NOT_BODIES and u.track_id >= 0]
    pairs = []
    for bi, b in enumerate(bars):
        bx, by = (b.xyxy[0] + b.xyxy[2]) / 2, b.xyxy[3]        # bar centre, bar bottom
        for ui, u in enumerate(bodies):
            if b.side in (0, 1) and u.side in (0, 1) and b.side != u.side:
                continue
            w, h = max(u.xyxy[2] - u.xyxy[0], 1.0), max(u.xyxy[3] - u.xyxy[1], 1.0)
            cost = abs(bx - (u.xyxy[0] + u.xyxy[2]) / 2) / w + abs(by - u.xyxy[1]) / h
            if cost < MATCH_LIMIT:
                pairs.append((cost, bi, ui))
    out: dict[int, float] = {}
    used_bars, used_units = set(), set()
    for _, bi, ui in sorted(pairs):                            # closest pairs first, one bar per unit
        if bi in used_bars or ui in used_units:
            continue
        frac = bar_fill(frame, bars[bi].xyxy, badge=bars[bi].cls == "bar-level")
        if frac is None:
            continue
        used_bars.add(bi)
        used_units.add(ui)
        out[bodies[ui].track_id] = float(np.clip(frac, 0.0, 1.0))
    return out
