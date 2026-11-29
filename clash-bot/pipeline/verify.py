"""Simulator check: re-drive many recorded matches in clashsim and score agreement with reality.

usage:
  python -m pipeline.verify --root $DATA_ROOT --replays runs/coverage/supported_replays.parquet \
      --out runs/verify_001 [--limit 2000] [--workers 32] [--record 5]

Writes results.parquet (one row per match, see pipeline/drive.py) and summary.json. --record N saves
the first N simulated matches as viewer logs in <out>/logs/ (open viewer/index.html and drag one in),
so you can watch the simulation next to the real replay on RoyaleAPI.

This is CPU work (no GPU needed): one match takes about 0.3-0.5 s on one core.
"""
from __future__ import annotations

import argparse
import json
import os
import traceback
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import polars as pl

from .drive import drive

ACTION_COLS = ['replay_tag', 'event_index', 'kind', 'side', 'card_key', 'replay_tick_20hz', 'native_x', 'native_y']
_OPTS = {}


def _init(opts):
    _OPTS.update(opts)


def _work(job):
    replay, plays = job
    log = Path(_OPTS['out']) / 'logs' / f"{replay['replay_tag']}.json" if replay.get('_record') else None
    try:
        res = drive(replay, plays, tower_level=_OPTS['tower_level'], log_path=log)
        res['error'], res['trace'] = None, None
    except Exception as exc:  # keep going; one bad match should not stop a 10k-match run
        res = dict(replay_tag=replay['replay_tag'], error=f'{type(exc).__name__}: {exc}',
                   trace=traceback.format_exc(limit=3))
    return res


def summarise(df: pl.DataFrame):
    ok = df.filter(pl.col('error').is_null())
    decided = ok.filter(pl.col('real_winner').is_not_null())
    n = decided.height
    agree = decided.filter(pl.col('real_winner') == pl.col('sim_winner')).height
    majority = max(Counter(decided['real_winner'].to_list()).values(), default=0)
    crowns_exact = ok.filter((pl.col('real_crowns_team') == pl.col('sim_crowns_team')) &
                             (pl.col('real_crowns_opponent') == pl.col('sim_crowns_opponent'))).height
    mae = lambda a, b: float((ok[a] - ok[b]).abs().mean() or 0.0)  # noqa: E731
    return dict(
        matches=df.height, errors=df.height - ok.height, decided_matches=n,
        result_agreement=round(agree / n, 4) if n else None,
        majority_baseline=round(majority / n, 4) if n else None,
        crowns_exact=round(crowns_exact / ok.height, 4) if ok.height else None,
        crown_mae_team=round(mae('real_crowns_team', 'sim_crowns_team'), 3),
        crown_mae_opponent=round(mae('real_crowns_opponent', 'sim_crowns_opponent'), 3),
        plays_with_elixir_deficit=int(ok['deficits'].sum() or 0),
        plays_on_illegal_tiles=int(ok['illegal_tiles'].sum() or 0),
        plays_after_sim_end=int(ok['plays_after_sim_end'].sum() or 0),
        total_plays=int(ok['n_plays'].sum() or 0),
        low_orientation_confidence=ok.filter(pl.col('orientation_confidence') < 0.8).height,
        mean_wall_s=round(float(ok['wall_s'].mean() or 0.0), 3),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--replays', required=True, help='supported_replays.parquet from pipeline.coverage')
    ap.add_argument('--out', default='runs/verify')
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--record', type=int, default=0, help='save viewer logs for the first N matches')
    ap.add_argument('--tower-level', default='auto', help="'auto' (lower median card level) or a number")
    a = ap.parse_args()

    out = Path(a.out)
    (out / 'logs').mkdir(parents=True, exist_ok=True)
    replays = pl.read_parquet(a.replays)
    if a.limit:
        replays = replays.head(a.limit)
    tags = replays['replay_tag'].to_list()
    acts = (pl.scan_parquet(str(Path(a.root) / 'actions' / '*.parquet'))
            .select(ACTION_COLS).filter(pl.col('replay_tag').is_in(tags)).collect())
    by_tag = {k[0]: g.to_dicts() for k, g in acts.group_by('replay_tag')}

    jobs = []
    for i, r in enumerate(replays.to_dicts()):
        r['_record'] = i < a.record
        jobs.append((r, by_tag.get(r['replay_tag'], [])))

    opts = dict(tower_level=a.tower_level, out=str(out))
    if a.workers > 1:
        with Pool(a.workers, initializer=_init, initargs=(opts,)) as pool:
            results = list(pool.imap_unordered(_work, jobs, chunksize=8))
    else:
        _init(opts)
        results = [_work(j) for j in jobs]

    df = pl.DataFrame(results, infer_schema_length=None)
    if 'error' not in df.columns:
        df = df.with_columns(pl.lit(None, dtype=pl.Utf8).alias('error'))
    df.write_parquet(out / 'results.parquet')
    s = summarise(df)
    s['options'] = vars(a)
    (out / 'summary.json').write_text(json.dumps(s, indent=2))
    print(json.dumps({k: v for k, v in s.items() if k != 'options'}, indent=2))
    errs = df.filter(pl.col('error').is_not_null())
    if errs.height:
        print(f'\n{errs.height} matches failed; first error:\n', errs['trace'][0] if 'trace' in errs.columns else errs['error'][0])


if __name__ == '__main__':
    main()
