"""End-to-end test of the data pipeline on a fake dataset built by clashsim itself.

Run with `pytest` or `python tests/test_pipeline.py`.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))

import make_fixture  # noqa: E402
from pipeline.replays import infer_bottom, parse_decks  # noqa: E402


def _run(*args):
    return subprocess.run([sys.executable, '-m', *args], cwd=ROOT, check=True, capture_output=True, text=True)


def test_parse_decks_finds_both_sides_and_evos():
    p = json.dumps({'battle': {'team': {'players': [{'deck': [{'card_key': 'knight-ev1', 'level': 16}]}]},
                               'opponent': {'players': [{'deck': [{'card_key': 'zap', 'level': 15}]}]}}})
    d = parse_decks(p)
    assert d['team'][0] == dict(key='knight-ev1', base='knight', level=16, evo=True)
    assert d['opponent'][0]['base'] == 'zap'


def test_infer_bottom():
    plays = [dict(kind='play_card', side='team', card_key='knight', native_y=26000),
             dict(kind='play_card', side='opponent', card_key='archers', native_y=5000),
             dict(kind='play_card', side='team', card_key='fireball', native_y=6000)]
    assert infer_bottom(plays, {'fireball'})[0] == 'opponent'


def test_end_to_end_reproduces_self_play():
    with tempfile.TemporaryDirectory() as tmp:
        data, cov, ver = Path(tmp) / 'data', Path(tmp) / 'cov', Path(tmp) / 'ver'
        make_fixture.main(data)
        _run('pipeline.coverage', '--root', str(data), '--out', str(cov))
        s = json.loads((cov / 'summary.json').read_text())
        assert s['replays'] == 8 and s['fully_supported'] == 6, s       # evo+ability and zap filtered out
        order = pl.read_csv(cov / 'unlock_order.csv')['card'].to_list()
        assert 'zap' in order
        _run('pipeline.verify', '--root', str(data), '--replays', str(cov / 'supported_replays.parquet'),
             '--out', str(ver), '--workers', '2', '--record', '1')
        v = json.loads((ver / 'summary.json').read_text())
        assert v['errors'] == 0, v
        assert v['crowns_exact'] == 1.0, v
        assert v['decided_matches'] == 0 or v['result_agreement'] == 1.0, v
        assert v['plays_with_elixir_deficit'] == 0 and v['plays_on_illegal_tiles'] == 0, v
        assert len(list((ver / 'logs').glob('*.json'))) == 1


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok  ', name)
