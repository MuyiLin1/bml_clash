"""Step 2: self-play for one run, up to a number of decisions. The run's recipe is in its name (v2_config.py).

usage: python v2_selfplay.py RUN_NAME TARGET_STEPS        e.g. python v2_selfplay.py S-base-s0 5000000
       python v2_selfplay.py --speed SIZE OUT_DIR STEPS     (speed test only: from scratch, nothing saved)

Starts from the pro Hog copy of the run's size, or carries on from the run's last checkpoint (v2_config.run_dir).
Our seat always plays Hog 2.6. Opponents (v2_config.MIX): itself 25%, the 12-deck field copy of the same size
60% (fixed weights, playing one of the 12 decks), scripted bots 15%. The run's own past versions are not added
to the pool, so the 60% stays 60% for the whole run.

With the "past" tag, a third of the pool battles (20% of all) are against frozen finished bots of the same size
(runs/v3/frozen, see v3_freeze.py) and are dealt Hog 2.6 on both sides: those bots only know Hog 2.6. RoyaleLearn
draws a battle's opponent and its deck independently, so two small patches (below) tie them together.

On reaching TARGET_STEPS it saves the bot as <run folder>/at/<N>M/ (for scoring) and exits 0.
Stopped early (Ctrl-C, or the driver pausing it) it checkpoints and exits 3, so the driver knows to resume it.
"""
import hashlib
import shutil
import sys

import msgspec
import torch

# Exact float32 on the GPU: TF32 rounding broke the importance-ratio check in the first self-play run (Nov 24).
# At the top so RoyaleLearn's worker processes, which re-import this file, get it too.
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
from royaleimitate.artifacts import artifact_digest
from royalelearn import Learner
from royalelearn import config as cfg

from common import DECK, build_env
from v2_config import (BATCH, FROZEN, LEASH_BUDGET, LOW_LR, MIX, N_ENVS, PRECISION, SCRIPTED, SIZES,
                       TRAIN_THREADS, clone_paths, field_decks, mlabel, parse_run, past_names, run_dir)

INTERRUPTED = 3
NEVER = 10**15
TOWER_WEIGHT = 0.5
PAST_PREFIX = "seed:past_"


def past_battles(roles):
    """The pool battles reserved for frozen bots: every third pool battle, in battle order."""
    from royalelearn.api.rollout import ROLE_POOL

    return set([b for b, role in enumerate(roles) if role == ROLE_POOL][::3])


def patch_for_past():
    """Tie "past" opponents to Hog 2.6 mirror battles (RoyaleLearn 0.5.26 draws opponent and deck apart).

    1. The deal: each reserved pool battle gets Hog 2.6 on both seats (the mirror deal) instead of a field deck.
    2. The draw: in a reserved battle only frozen bots ("seed:past_*") may be drawn, and in any other pool battle
       only the rest (the field copy). If a battle's kind of opponent is not resident at that moment, the draw
       falls back to RoyaleLearn's own weights, so a battle is never left without an opponent.
    """
    import numpy as np
    from royalelearn.ladder import matchmaker as mm
    from royalelearn.ladder import seat_decks as sd
    from royalelearn.rollout import inline
    from royalelearn.rollout.envspec import ComponentSpec

    original_deals = sd.battle_state_mutators

    def deals(config, geometry):
        out = list(original_deals(config, geometry))
        if not out:
            return tuple(out)
        roles = mm.MixMatchmaker(config.master_seed, config.ladder, n_battles=geometry.n_battles,
                                 scripted_ids=config.ladder.scripted_opponents)
        for battle in past_battles([roles.role_of(b) for b in range(geometry.n_battles)]):
            kwargs = {**out[battle].kwargs, "mirror_p": 1.0, "seat": "either", "pool": None}
            out[battle] = ComponentSpec(cls=out[battle].cls, kwargs=kwargs)
        return tuple(out)

    sd.battle_state_mutators = deals
    inline.battle_state_mutators = deals

    original_assign, original_weights = mm.MixMatchmaker.assign, mm.MixMatchmaker.weights

    def assign(self, battle, *args, **kwargs):
        self._past_battle = battle
        try:
            return original_assign(self, battle, *args, **kwargs)
        finally:
            self._past_battle = None

    def weights(self, residents, *args, **kwargs):
        w = np.asarray(original_weights(self, residents, *args, **kwargs), dtype=float)
        battle = getattr(self, "_past_battle", None)
        if battle is None or self.n_battles is None:
            return w
        reserved = past_battles([self.role_of(b) for b in range(self.n_battles)])
        is_past = np.array([str(r).startswith(PAST_PREFIX) for r in residents])
        keep = is_past if battle in reserved else ~is_past
        if not keep.any() or (w * keep).sum() <= 0:
            return w
        w = w * keep
        return w / w.sum()

    mm.MixMatchmaker.assign = assign
    mm.MixMatchmaker.weights = weights


def make_learner(save_dir, size, tags=(), seed=0, warm=True):
    channels, blocks, critic = SIZES[size]
    pro, field = clone_paths(size)
    extensions = {}
    if warm:
        extensions["warm_start"] = {"init": {"path": str(pro), "sha256": artifact_digest(pro),
                                             "self_test_atol": 1e-4}}
    if "leash" in tags:
        extensions["imitation"] = {
            "references": {"pro": {"kind": "snapshot", "path": str(pro), "sha256": artifact_digest(pro),
                                   "self_test_atol": 1e-4}},
            "regularisers": [{"kind": "reference_kl", "name": "pro", "reference": "pro",
                              "budget": {"kind": "constant", "value": LEASH_BUDGET}}],
        }
    learner = Learner(
        build_env,
        save_dir=str(save_dir),
        opponent="self",
        n_envs=N_ENVS,
        device="cuda",
        threads=TRAIN_THREADS,
        seed=seed,
        checkpoint_every=500_000,
        trunk_channels=channels,
        trunk_blocks=blocks,
        critic_hidden=critic,
        steps_per_update=next((BATCH[t] for t in tags if t in BATCH), 1024),
        policy_lr=LOW_LR if "lr" in tags else 2e-4,
        critic_lr=LOW_LR if "lr" in tags else 2e-4,
        ppo_ent_coef=0.01 if "explore" in tags else None,
        extensions=extensions,
    )
    if warm:
        weights = (field / "actor.safetensors").read_bytes()
        seeds = [cfg.SeedSnapshot(name="field", path=str(field), sha256=hashlib.sha256(weights).hexdigest())]
        if "past" in tags:
            names = past_names(size)
            if not names:
                raise SystemExit(f"no frozen bots of size {size} in {FROZEN}: run v3_freeze.py first")
            # Drawn only in their reserved battles, among themselves by RoyaleLearn's usual weighting.
            for name in names:
                digest = hashlib.sha256((FROZEN / name / "actor.safetensors").read_bytes()).hexdigest()
                seeds.append(cfg.SeedSnapshot(name=f"past_{name}", path=str(FROZEN / name), sha256=digest))
        learner._settings["ladder"] = msgspec.structs.replace(
            learner._settings["ladder"],
            mix=MIX,
            seed_snapshots=tuple(seeds),
            max_resident_opponents=max(2, len(seeds)),   # every opponent stays loaded (all are small)
            seat_decks=cfg.SeatDecks(deck=tuple(DECK), field=tuple(tuple(d) for d in field_decks())),
            scripted_opponents=SCRIPTED,
            candidate_every_env_steps=NEVER,     # no past versions in the pool: the field copy keeps its 60%
            floor_admit_every_env_steps=NEVER,
        )
    learner._settings["net"] = msgspec.structs.replace(learner._settings["net"], autocast_dtype=PRECISION)
    # The "nothing changed since the game was played" check: exact float32, allow 0.1% (see step3_selfplay.py).
    ppo = learner._settings["ppo"]
    learner._settings["ppo"] = msgspec.structs.replace(
        ppo, ratio_atol={**ppo.ratio_atol, "float32": 1e-3, "tf32": 0.02})
    if "towers" in tags:
        # RoyaleLearn trains on its own reward (royalelearn.rewards.default_potential_reward: win 1, crown 0.2,
        # tower_hp 0.1, elixir 0.05), not the env's; the variation raises its tower weight to 0.5.
        config = learner.config
        reward = msgspec.structs.replace(config.env.reward_fn, kwargs={"tower_hp": TOWER_WEIGHT})
        learner._config = cfg.validate(msgspec.structs.replace(
            config, env=msgspec.structs.replace(config.env, reward_fn=reward)))
    return learner


def export(save_dir, target):
    """Copy the newest checkpoint's network out as a bot folder that Learner.load_policy reads."""
    from royalelearn.checkpoint import DirCheckpointStore

    latest = DirCheckpointStore(save_dir).latest()
    out = save_dir / "at" / mlabel(target)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    shutil.copy(latest / "actor_critic" / "actor.safetensors", out / "actor.safetensors")
    for name in ("policy.json", "environment.json"):
        if (save_dir / name).is_file():
            shutil.copy(save_dir / name, out / name)
    print(f"bot saved: {out} (from checkpoint {latest.name})", flush=True)


def main():
    if sys.argv[1] == "--speed":
        size, out, steps = sys.argv[2], sys.argv[3], int(sys.argv[4])
        make_learner(out, size, warm=False).learn(total_steps=steps)
        return 0
    name, target = sys.argv[1], int(sys.argv[2])
    size, tags, seed = parse_run(name)
    save_dir = run_dir(name)
    if "past" in tags:
        patch_for_past()
    learner = make_learner(save_dir, size, tags, seed)
    learner.learn(total_steps=target)
    if learner.steps < target:
        print(f"stopped at {learner.steps:,} of {target:,} steps; run again to carry on", flush=True)
        return INTERRUPTED
    export(save_dir, target)
    return 0


# Required: RoyaleLearn's worker processes re-import this file.
if __name__ == "__main__":
    sys.exit(main())
