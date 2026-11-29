"""Index the replays and measure how much of the dataset clashsim can simulate.

usage:
  python -m pipeline.coverage --root $DATA_ROOT --out runs/coverage [--evo-as-base] [--require x-bow]

Writes to --out:
  index.parquet              one row per replay: mode, result, crowns, both decks and levels, play counts
  card_frequency.csv         every card seen, how many replays use it, and whether clashsim supports it
  unlock_order.csv           which missing cards to implement first, by how many replays each one unlocks
  supported_replays.parquet  replays clashsim can re-drive completely (input to pipeline.verify)
  summary.json               headline numbers

unlock_order.csv is the engine to-do list: it is greedy, so card k is the one that unlocks the most
additional replays given cards 1..k-1 are already done.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import polars as pl

from clashsim import stats

from .replays import SIDES, base_key, dataset, is_evo, parse_decks

REPLAY_COLS = ['replay_tag', 'battle_type', 'game_mode', 'result', 'team_crowns', 'opponent_crowns',
               'event_count', 'payload_json']


def build_index(root):
    rows = []
    for batch in dataset(root, 'replays').to_batches(columns=REPLAY_COLS, batch_size=2048):
        for r in batch.to_pylist():
            decks = parse_decks(r.pop('payload_json'))
            for side in SIDES:
                d = decks[side] or []
                r[f'deck_{side}'] = [c['key'] for c in d]
                r[f'levels_{side}'] = [int(c['level']) if c['level'] is not None else None for c in d]
            rows.append(r)
    idx = pl.DataFrame(rows, infer_schema_length=None)

    acts = pl.scan_parquet(str(Path(root) / 'actions' / '*.parquet'))
    per = (acts.group_by('replay_tag').agg(
        n_plays=(pl.col('kind') == 'play_card').sum(),
        n_abilities=(pl.col('kind') == 'activate_ability').sum(),
        last_tick=pl.col('replay_tick_20hz').max(),
        played_team=pl.col('card_key').filter((pl.col('side') == 'team') & pl.col('card_key').is_not_null()).unique(),
        played_opponent=pl.col('card_key').filter((pl.col('side') == 'opponent') & pl.col('card_key').is_not_null()).unique(),
    ).collect())
    return idx.join(per, on='replay_tag', how='left')


def missing_cards(row, supported, evo_as_base):
    """Cards in this match that clashsim cannot simulate (deck cards plus anything actually played)."""
    need = set()
    for side in SIDES:
        for k in row[f'deck_{side}'] or []:
            need.add(base_key(k) if evo_as_base else k)
        for k in row[f'played_{side}'] or []:
            need.add(k)
    return frozenset(k for k in need if k not in supported)


def greedy_unlock(missing_sets: Counter, steps=60):
    done, order, unlocked_total = set(), [], missing_sets.get(frozenset(), 0)
    for _ in range(steps):
        unlock, score = Counter(), Counter()
        for s, n in missing_sets.items():
            rest = s - done
            if not rest:
                continue
            if len(rest) == 1:
                unlock[next(iter(rest))] += n
            for c in rest:
                score[c] += n / len(rest)
        if not score:
            break
        best = max(score, key=lambda c: (unlock[c], score[c]))
        done.add(best)
        unlocked_total += unlock[best]
        order.append(dict(rank=len(order) + 1, card=best, unlocks=unlock[best],
                          cumulative_unlocked=unlocked_total, partial_score=round(score[best], 1)))
    return order


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--out', default='runs/coverage')
    ap.add_argument('--evo-as-base', action='store_true',
                    help='treat evolved cards as their base card (approximation; more replays qualify)')
    ap.add_argument('--allow-abilities', action='store_true',
                    help='keep replays with champion ability activations (clashsim ignores them)')
    ap.add_argument('--require', action='append', default=[],
                    help='keep only replays where at least one side plays this card (repeatable)')
    ap.add_argument('--modes', nargs='*', help='keep only these game_mode values, e.g. Ranked')
    ap.add_argument('--reuse-index', action='store_true', help='reuse <out>/index.parquet if present')
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ipath = out / 'index.parquet'
    if a.reuse_index and ipath.exists():
        idx = pl.read_parquet(ipath)
    else:
        idx = build_index(a.root)
        idx.write_parquet(ipath)

    supported = set(stats.cards())
    rows = idx.to_dicts()
    no_deck = sum(1 for r in rows if not r['deck_team'] or not r['deck_opponent'])

    # card frequency (by replay, either side)
    freq, evo_freq = Counter(), Counter()
    for r in rows:
        seen = {k for s in SIDES for k in (r[f'deck_{s}'] or [])}
        for k in seen:
            freq[base_key(k)] += 1
            if is_evo(k):
                evo_freq[base_key(k)] += 1
    pl.DataFrame([dict(card=k, replays=n, share=round(n / max(1, len(rows)), 4), evo_replays=evo_freq[k],
                       supported=k in supported) for k, n in freq.most_common()]
                 ).write_csv(out / 'card_frequency.csv')

    # what blocks each replay
    keep, blockers = [], Counter()
    for r in rows:
        if a.modes and r['game_mode'] not in a.modes:
            continue
        if a.require:
            cards = {base_key(k) for s in SIDES for k in (r[f'deck_{s}'] or [])}
            if not all(c in cards for c in a.require):
                continue
        miss = missing_cards(r, supported, a.evo_as_base)
        if (r['n_abilities'] or 0) > 0 and not a.allow_abilities:
            miss = miss | {'<champion ability>'}
        if not r['deck_team'] or not r['deck_opponent'] or len(r['deck_team']) != 8 \
                or len(r['deck_opponent']) != 8:
            miss = miss | {'<deck not parsed>'}
        blockers[miss] += 1
        if not miss:
            keep.append(r['replay_tag'])

    order = greedy_unlock(blockers)
    pl.DataFrame(order or [dict(rank=0, card='', unlocks=0, cumulative_unlocked=0, partial_score=0.0)]
                 ).write_csv(out / 'unlock_order.csv')
    idx.filter(pl.col('replay_tag').is_in(keep)).write_parquet(out / 'supported_replays.parquet')

    considered = sum(blockers.values())
    summary = dict(
        replays=len(rows), considered_after_filters=considered, decks_not_parsed=no_deck,
        fully_supported=len(keep), fully_supported_share=round(len(keep) / max(1, considered), 4),
        clashsim_cards=len(supported), distinct_cards_in_data=len(freq),
        unsupported_cards_in_data=sum(1 for k in freq if k not in supported),
        game_modes=dict(Counter(r['game_mode'] for r in rows).most_common()),
        battle_types=dict(Counter(r['battle_type'] for r in rows).most_common()),
        top_unlocks=order[:10], options=vars(a))
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k not in ('options',)}, indent=2))
    if no_deck > 0.5 * max(1, len(rows)):
        print('\nWARNING: most decks were not found in payload_json. Print one payload and adjust '
              'pipeline/replays.py:parse_decks (see README, "First real run").')


if __name__ == '__main__':
    main()
