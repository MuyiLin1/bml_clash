"""Build a tiny fake IL_Replay in the real Parquet schema, from matches clashsim plays against itself.

Because the "recorded" matches come from clashsim, re-driving them must reproduce every result exactly.
That makes this a test of the plumbing (ticks, tile units, which side is at the bottom, deck parsing),
not of the physics.

usage: python tests/make_fixture.py /tmp/fake_il_replay
"""
import json
import sys
import uuid
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clashsim import DECKS, Game, HeuristicPolicy  # noqa: E402

SCHEMA = 'royaleapi-replay-parquet.v1'


def deck_json(keys, level):
    return [dict(card_key=k, level=level, name=k.replace('-', ' ').title()) for k in keys]


def make(n=8, seed0=0):
    replays, actions = [], []
    for m in range(n):
        tag = uuid.UUID(int=m + 1).hex
        blue_deck, red_deck = (DECKS['xbow-3.0'], DECKS['hog-2.6']) if m % 2 == 0 else (DECKS['hog-2.6'], DECKS['xbow-3.0'])
        g = Game(blue_deck, red_deck, seed=seed0 + m)
        g.run({'blue': HeuristicPolicy(seed=m), 'red': HeuristicPolicy(seed=m + 100)})
        team_colour = 'blue' if m % 4 < 2 else 'red'          # half the matches have "team" at the top
        opp_colour = 'red' if team_colour == 'blue' else 'blue'
        side = {team_colour: 'team', opp_colour: 'opponent'}
        decks = {'blue': list(blue_deck), 'red': list(red_deck)}
        n_ev = 0
        for t, kind, p in g.events:
            if kind != 'play':
                continue
            tick = int(round(t / 0.05))
            actions.append(dict(
                schema_version=SCHEMA, replay_tag=tag, event_index=n_ev, source_index=n_ev, kind='play_card',
                side=side[p['team']], card_key=p['card'], card_play_number=1, replay_tick_20hz=tick,
                time_seconds=tick / 20, form_at_play='unknown', ability_source_authoritative=None,
                native_x=int(round(p['x'] * 1000)), native_y=int(round(p['y'] * 1000)),
                grid_x=int(p['x']), grid_y=int(p['y']), arena_column=chr(65 + int(p['x'])), arena_row=int(p['y']) + 1,
                deck_card_key_candidates=[p['card']], ability_source_candidates=[], event_json='{}'))
            n_ev += 1
        team_deck, opp_deck = decks[team_colour], decks[opp_colour]
        if m == n - 2:   # one match uses an evolved card and a champion ability: must be filtered out
            team_deck = ['knight-ev1' if k == 'knight' else k for k in team_deck]
            actions.append(dict(actions[-1], event_index=n_ev, kind='activate_ability', card_key=None,
                                ability_source_authoritative=False))
        if m == n - 1:   # one match has a card clashsim does not know
            opp_deck = ['zap' if k == 'ice-spirit' else k for k in opp_deck]
        winner = g.winner
        result = 'victory' if winner == team_colour else 'defeat' if winner == opp_colour else 'draw'
        payload = dict(battle=dict(
            battle_type='pathOfLegend', game_mode='Ranked',
            team=dict(crowns=g.crowns[team_colour], players=[dict(average_elixir=3.0, deck=deck_json(team_deck, 11))]),
            opponent=dict(crowns=g.crowns[opp_colour], players=[dict(average_elixir=3.0, deck=deck_json(opp_deck, 11))])))
        replays.append(dict(schema_version=SCHEMA, replay_tag=tag, battle_type='pathOfLegend', game_mode='Ranked',
                            result=result, team_crowns=g.crowns[team_colour], opponent_crowns=g.crowns[opp_colour],
                            event_count=n_ev, warning_count=0, payload_json=json.dumps(payload),
                            requested_player_tag=''))
    return replays, actions


def main(root):
    root = Path(root)
    (root / 'replays').mkdir(parents=True, exist_ok=True)
    (root / 'actions').mkdir(parents=True, exist_ok=True)
    replays, actions = make()
    pq.write_table(pa.Table.from_pylist(replays), root / 'replays' / 'part-00000.parquet')
    pq.write_table(pa.Table.from_pylist(actions), root / 'actions' / 'part-00000.parquet')
    print(f'{len(replays)} replays, {len(actions)} actions -> {root}')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '/tmp/fake_il_replay')
