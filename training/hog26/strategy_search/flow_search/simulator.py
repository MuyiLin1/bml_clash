"""RoyaleGym integration. Only simulator runs need the training dependencies."""

import sys
from pathlib import Path

import numpy as np

from .policy import choose_action


class Simulator:
    mode = "simulator"

    def __init__(self, hog: Path, bot: Path, search_pairs: int, pairs: int):
        # The existing hog26 scripts use sibling imports such as "from common".
        if not (hog / "v2_lookahead.py").is_file():
            raise ValueError("--hog must point to the training/hog26 directory")
        sys.path.insert(0, str(hog.resolve()))
        import torch
        from royalegym import make_env
        from common import DECK
        from v2_config import RULER, clone_paths, field_decks, field_names
        from v2_lookahead import load

        torch.set_num_threads(1)
        self.make_env = make_env
        self.own_deck = DECK
        self.decks = field_decks()
        self.deck_names = field_names()
        if len(self.decks) != 12 or len(self.deck_names) != 12:
            raise ValueError("Expected 12 named opponents in runs/field/decks.json")

        clone_path, field_path = clone_paths("XS")
        self.actor = load(str(bot), 0)
        self.clone = load(str(clone_path), 1)
        self.field = load(str(field_path), 2)
        self.ruler = load(str(RULER), 3)
        self.search_pairs = search_pairs
        self.test_pairs = pairs

    def play_game(self, env, opponent, strategy, deck_index, seed, blue):
        """Run one battle from public observations. Only read the result at the end."""
        me, them = ("blue", "red") if blue else ("red", "blue")
        # Reset all four sampling streams for paired comparisons. _rng follows
        # v2_lookahead.load and should be checked after RoyaleLearn upgrades.
        streams = np.random.SeedSequence([seed, deck_index]).spawn(4)
        self.actor._rng, self.clone._rng, opponent._rng, gate = map(np.random.default_rng, streams)
        observations, _ = env.reset(seed=seed)
        while env.agents:
            actor_move = self.actor(observations[me])
            clone_move = self.clone(observations[me])
            move = choose_action(actor_move, clone_move, strategy, gate)
            actions = {me: move, them: opponent(observations[them])}
            observations, *_ = env.step(actions)

        state = env.battle_state
        if not state.game_over:
            raise RuntimeError("Battle ended without a terminal state. Check truncation.")
        if state.winner not in (0, 1):
            return 0.5
        my_team = 0 if blue else 1
        return float(state.winner == my_team)

    def evaluate(self, strategy: np.ndarray, seed: int, final: bool) -> np.ndarray:
        """Play each seed from both sides against the field or the held-out ruler."""
        opponent = self.ruler if final else self.field
        pairs = self.test_pairs if final else self.search_pairs
        outcomes = []
        for index, deck in enumerate(self.decks):
            for blue in (True, False):
                decks = [self.own_deck, deck] if blue else [deck, self.own_deck]
                env = self.make_env(deck=decks)
                try:
                    for battle_seed in range(seed, seed + pairs):
                        score = self.play_game(env, opponent, strategy, index, battle_seed, blue)
                        outcomes.append(score)
                finally:
                    env.close()
        return np.array(outcomes)
