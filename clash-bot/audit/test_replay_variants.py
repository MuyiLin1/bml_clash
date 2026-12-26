import unittest

from validate_replays import ROOT, Game, TimelineGame, replay, load_cases, mirrored_lanes, resolve_play, stats


class TestVariants(unittest.TestCase):
    def resolve(self, form='unknown', number=3, strict=False):
        event = dict(kind='play_card', card_key='goblin-barrel', card_play_number=number,
                     deck_card_key_candidates=['goblin-barrel-ev1'], form_at_play=form)
        return resolve_play(event, {'goblin-barrel-ev1': 16}, stats.cards(), not strict)

    def test_recorded_form_overrides_cycle(self):
        self.assertFalse(self.resolve('base')[3])
        self.assertTrue(self.resolve('evolved', 1)[3])

    def test_inference_and_strict_mode(self):
        self.assertEqual(self.resolve()[1:], (16, 'goblin-barrel-ev1', True, 'inferred evolution'))
        self.assertFalse(self.resolve(number=2)[3])
        self.assertIsNone(self.resolve(strict=True))

    def test_hero_fallback_and_ambiguity(self):
        event = dict(kind='play_card', card_key='berserker')
        deck = {'berserker-hero': 16}
        self.assertEqual(resolve_play(event, deck, stats.cards(), True),
                         ('berserker', 16, 'berserker-hero', False, 'base approximation'))
        deck['berserker'] = 11
        self.assertIsNone(resolve_play(event, deck, stats.cards(), True))
        self.assertIsNone(resolve_play(dict(kind='activate_ability', card_key=None),
                                       deck, stats.cards(), True))


class TestOrientation(unittest.TestCase):
    def test_horizontal_transform_on_recorded_commands(self):
        for name in ('replay-validation.json', 'replay-diagnostic-input.json'):
            for case in load_cases(ROOT/name):
                flip = mirrored_lanes(case)
                for e in case['events']:
                    pos = e.get('coordinates')
                    if pos:
                        x = pos['native_world_units']['x']
                        self.assertEqual(18000-x if flip else x, pos['raw_royaleapi_units']['x'])

    def test_reject_mixed_orientation(self):
        with self.assertRaises(ValueError):
            mirrored_lanes({'events': [{'coordinates': {'inversion_applied': b}}
                                       for b in (True, False)]})


class TestReplayTimeline(unittest.TestCase):
    def test_normal_rules_reach_last_overtime_command(self):
        cases = {c['source_row']: c for c in load_cases(ROOT / 'replay-validation.json')}
        for row, count in ((15, 92), (33, 67)):
            with self.subTest(row=row):
                case = cases[row]
                normal = replay(case, True)
                self.assertEqual(normal['actions_applied'], count)
                self.assertEqual(normal['actions_after_simulator_end'], 0)
                last = max(e['replay_tick_20hz'] for e in case['events'])
                self.assertGreater(normal['first_verdict']['tick'], last)
                self.assertTrue(normal['crowns_match'])
                if row == 15:
                    self.assertEqual(normal['observed']['opponent']['hp']['princess_left'], 154)

    def test_timing_estimate_requires_a_real_overtime_verdict(self):
        from physics_audit import overtime_timing
        self.assertIsNone(overtime_timing(None, 210))
        self.assertIsNone(overtime_timing({'tick': 3600}, 184.55))
        timing = overtime_timing({'tick': 4000}, 204.55)
        self.assertEqual(timing['raw_gap_seconds'], 4.55)
        self.assertEqual(timing['estimated_sim_minus_recorded_seconds'], 0)

    def test_diagnostic_only_continues_through_regulation_lead(self):
        deck = list(stats.cards())[:8]
        for cls in (Game, TimelineGame):
            game = cls(deck, deck)
            game.tick_n = 3599
            game.crowns['blue'] = 1
            game.step()
            self.assertEqual(game.over, cls is Game)
        self.assertEqual(game.first_verdict['tick'], 3600)

    def test_terminal_king_loss_still_stops_timeline(self):
        game = TimelineGame(list(stats.cards())[:8], list(stats.cards())[:8])
        king = next(e for e in game.towers('red') if e.tower == 'king')
        king.hp = 0
        game.step()
        self.assertTrue(game.over)
        self.assertEqual(game.first_verdict['winner'], 'blue')
        self.assertEqual(game.first_verdict['tick'], 1)
