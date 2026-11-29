"""Reading the IL_Replay dataset (VanguardX101/IL_Replay on Hugging Face).

Layout on disk after `python -m pipeline.download`:
    $DATA_ROOT/replays/part-*.parquet   one row per match; deck info lives inside payload_json
    $DATA_ROOT/actions/part-*.parquet   one row per card play or champion ability, joined by replay_tag

Facts about the actions table that the code relies on (checked on the dataset viewer, Nov 2026):
  - replay_tick_20hz is a tick count at 20 Hz, the same tick as clashsim (DT = 0.05 s).
  - native_x / native_y are in thousandths of a tile, the same units as clashsim after dividing by 1000.
  - kind is 'play_card' or 'activate_ability'; side is 'team' or 'opponent'.
  - card_key has no evolution suffix; evolved cards show up as '<key>-ev1' in the deck and in
    deck_card_key_candidates, and form_at_play (evolved or not) is mostly 'unknown'.

NOT yet checked on real files (check these on the first real run, see README):
  - the exact nesting of decks inside payload_json (parse_decks tries several layouts);
  - which side sits at the bottom of the native frame (infer_bottom works it out per match).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pyarrow.dataset as ds

SCHEMA = 'royaleapi-replay-parquet.v1'
TILE = 1000.0
SIDES = ('team', 'opponent')
_EVO = re.compile(r'-ev\d+$')


def base_key(key: str) -> str:
    """'firecracker-ev1' -> 'firecracker'."""
    return _EVO.sub('', key)


def is_evo(key: str) -> bool:
    return bool(_EVO.search(key))


def dataset(root, table):
    path = Path(root) / table
    if not path.exists():
        raise FileNotFoundError(f'{path} not found. Run `python -m pipeline.download --root {root}` first.')
    return ds.dataset(str(path), format='parquet')


# --------------------------------------------------------------------------- decks from payload_json
def _find_side(obj, side, depth=0):
    """Return the dict for 'team' or 'opponent', wherever it sits in the payload."""
    if depth > 4 or not isinstance(obj, dict):
        return None
    v = obj.get(side)
    if isinstance(v, dict) and ('players' in v or 'deck' in v or 'cards' in v):
        return v
    if isinstance(v, list) and v and isinstance(v[0], dict):
        return {'players': v}
    for child in obj.values():
        if isinstance(child, dict):
            found = _find_side(child, side, depth + 1)
            if found is not None:
                return found
    return None


def parse_decks(payload_json: str):
    """-> {'team': [{'key','base','level','evo'}, ...], 'opponent': [...]}; a side is None if not found."""
    try:
        obj = json.loads(payload_json)
    except (TypeError, ValueError):
        return {s: None for s in SIDES}
    out = {}
    for side in SIDES:
        s = _find_side(obj, side)
        deck = None
        if s is not None:
            player = (s.get('players') or [s])[0]
            cards = player.get('deck') or player.get('cards')
            if isinstance(cards, list):
                deck = []
                for c in cards:
                    key = c.get('card_key') or c.get('key')
                    if not key:
                        continue
                    deck.append(dict(key=key, base=base_key(key), level=c.get('level'), evo=is_evo(key)))
        out[side] = deck or None
    return out


# --------------------------------------------------------------------------- orientation
def infer_bottom(plays, spell_keys):
    """Which side ('team' or 'opponent') deploys at the bottom (small native_y) of the arena.

    Troops and buildings are placed on your own half almost always, so the side whose non-spell plays
    sit mostly below the river is the bottom side. Returns (side, confidence in [0.5, 1]).
    """
    votes = {'team': [0, 0], 'opponent': [0, 0]}     # [below river, above river]
    for p in plays:
        if p['kind'] != 'play_card' or p['card_key'] in spell_keys or p['side'] not in votes:
            continue
        y = p['native_y'] / TILE
        votes[p['side']][0 if y < 16 else 1] += 1
    team_bottom = votes['team'][0] + votes['opponent'][1]
    team_top = votes['team'][1] + votes['opponent'][0]
    total = team_bottom + team_top
    if total == 0:
        return 'team', 0.5
    return ('team', team_bottom / total) if team_bottom >= team_top else ('opponent', team_top / total)
