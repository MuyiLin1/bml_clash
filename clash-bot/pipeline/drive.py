"""Re-drive one recorded match inside clashsim and compare the outcome with what really happened.

The recorded card plays are applied at their recorded tick and tile, open-loop: the simulator does not
get to react, so once it drifts from the real match the later plays can land in situations that never
happened. Result and crown agreement are therefore coarse checks, and the per-play diagnostics
(elixir the simulator thinks was missing, plays on tiles it thinks are illegal) say where it drifts.
"""
from __future__ import annotations

import statistics
import time

from clashsim import Game, Recorder, stats
from clashsim.rules import Config

from .replays import TILE, base_key, infer_bottom

ELIXIR_TOL = 0.5     # recorded play counts as "unaffordable in the sim" below cost - this


def _level(levels, default):
    vals = [v for v in (levels or []) if v is not None]
    return int(round(statistics.median(vals))) if vals else default


def real_winner(result):
    return {'victory': 'team', 'defeat': 'opponent'}.get(result)   # draws and unknowns -> None


def drive(replay: dict, plays: list[dict], tower_level='auto', default_level=11, log_path=None,
          tail_seconds=None):
    """replay: a row of index.parquet; plays: its rows from the actions table (any order).
    log_path: if given, save the simulated match there as a viewer log."""
    t0 = time.perf_counter()
    recorder = Recorder() if log_path else None
    spells = {k for k, c in stats.cards().items() if c['type'] == 'spell'}
    bottom, conf = infer_bottom(plays, spells)
    colour = {bottom: 'blue', ('opponent' if bottom == 'team' else 'team'): 'red'}

    decks = {s: [base_key(k) for k in replay[f'deck_{s}']] for s in ('team', 'opponent')}
    lv = {s: _level(replay[f'levels_{s}'], default_level) for s in decks}
    cfg = Config()
    cfg.rules.tower_level = min(lv.values()) if tower_level == 'auto' else int(tower_level)
    by_colour = {colour[s]: s for s in decks}
    g = Game(decks[by_colour['blue']], decks[by_colour['red']],
             level_blue=lv[by_colour['blue']], level_red=lv[by_colour['red']], config=cfg, seed=0)

    seq = sorted((p for p in plays if p['kind'] == 'play_card' and p['card_key']),
                 key=lambda p: (p['replay_tick_20hz'], p.get('event_index') or 0))
    diag = dict(deficits=0, worst_deficit=0.0, illegal_tiles=0, plays_after_sim_end=0)
    i = 0
    if recorder:
        recorder.capture(g)
    while i < len(seq):
        while i < len(seq) and seq[i]['replay_tick_20hz'] <= g.tick_n:
            p = seq[i]
            i += 1
            if g.over:
                diag['plays_after_sim_end'] += 1
                continue
            team, key = colour[p['side']], p['card_key']
            x, y = p['native_x'] / TILE, p['native_y'] / TILE
            short = stats.card(key)['e'] - g.elixir[team]
            if short > ELIXIR_TOL:
                diag['deficits'] += 1
                diag['worst_deficit'] = max(diag['worst_deficit'], round(short, 2))
            if not g.can_deploy(team, key, x, y)[0]:
                diag['illegal_tiles'] += 1
            g.play(team, key, x, y, enforce=False)
        if g.over:
            diag['plays_after_sim_end'] += len(seq) - i
            break
        g.step()
        if recorder:
            recorder.capture(g)

    limit = g.rules.regulation + g.rules.overtime + 1
    if tail_seconds is not None:
        limit = min(limit, g.t + tail_seconds)
    while not g.over and g.t < limit:
        g.step()
        if recorder:
            recorder.capture(g)

    if recorder:
        recorder.save(log_path, g, decks={colour[s]: decks[s] for s in decks})
    sim_side = {v: k for k, v in colour.items()}
    sim_winner = sim_side.get(g.winner) if g.winner else None
    return dict(
        replay_tag=replay['replay_tag'], game_mode=replay.get('game_mode'),
        bottom_side=bottom, orientation_confidence=round(conf, 3),
        level_team=lv['team'], level_opponent=lv['opponent'], tower_level=cfg.rules.tower_level,
        real_winner=real_winner(replay['result']), sim_winner=sim_winner,
        real_crowns_team=replay['team_crowns'], real_crowns_opponent=replay['opponent_crowns'],
        sim_crowns_team=g.crowns[colour['team']], sim_crowns_opponent=g.crowns[colour['opponent']],
        n_plays=len(seq), last_play_s=round(seq[-1]['replay_tick_20hz'] * 0.05, 2) if seq else 0.0,
        sim_end_s=round(g.t, 2), wall_s=round(time.perf_counter() - t0, 3), **diag)
