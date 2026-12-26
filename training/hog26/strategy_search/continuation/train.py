"""Distill V3 or continue its full shared actor and critic with on-policy PPO."""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import msgspec
import torch
from royalelearn import Learner
from royalelearn.learn.nets import ValueHead, build_actor
from royalelearn.learner import write_policy_record
from safetensors.torch import save_file

from .model import V3, digest, distribution, subset
from .rollout import Pool


def student(spec, config, device, seed):
    """Initialize both heads exactly as in RoyaleLearn's shared-trunk factory."""
    generator = torch.Generator().manual_seed(seed)
    actor = build_actor(spec, config)
    critic = ValueHead(spec, config)
    actor.initialise(generator)
    critic.initialise(generator)
    return SimpleNamespace(
        actor=actor.to(device), critic=critic.to(device), device=device
    )


def save(model, spec, config, source, path):
    """An independently loadable player plus matching value weights for continuation."""
    path.mkdir()
    write_policy_record(path, spec, config)
    (path / "environment.json").write_bytes((source / "environment.json").read_bytes())
    for name, module, prefix in (
        ("actor", model.actor, "actor"),
        ("critic", model.critic, "value_head"),
    ):
        save_file(
            {
                f"{prefix}.{k}": v.detach().cpu().contiguous()
                for k, v in module.state_dict().items()
            },
            path / f"{name}.safetensors",
        )
    Learner.load_policy(path)


def update(model, rows, optimizer, args, distilling):
    """Teacher batches only train imitation. PPO uses fresh student actions and GAE."""
    obs, values, old, actions, advantage = rows
    returns = values + advantage
    advantage = (advantage - advantage.mean()) / advantage.std(
        unbiased=False
    ).clamp_min(1e-6)
    totals = torch.zeros(3, device=model.device)
    count = 0
    for _ in range(args.epochs):
        for i in torch.randperm(len(actions), device=model.device).split(args.batch):
            x = subset(obs, i)
            hidden = model.actor.trunk(x)
            log = distribution(model.actor.head, hidden, x)
            value = model.critic(hidden, x)
            kl = (old[i].exp() * (old[i] - log)).sum(1).mean()
            if distilling:
                policy_loss = kl
                target = values[i]
            else:
                ratio = (log - old[i]).gather(1, actions[i, None]).flatten().exp()
                policy_loss = -torch.minimum(
                    ratio * advantage[i], ratio.clamp(0.8, 1.2) * advantage[i]
                ).mean()
                target = returns[i]
            mse = (value - target).square().mean()
            optimizer.zero_grad(set_to_none=True)
            (policy_loss + 0.5 * mse).backward()
            torch.nn.utils.clip_grad_norm_(
                optimizer.param_groups[0]["params"], 0.5, error_if_nonfinite=True
            )
            optimizer.step()
            totals += torch.stack([policy_loss, mse, kl]).detach() * len(i)
            count += len(i)
    return dict(
        zip(("policy_loss", "value_mse", "batch_kl"), (totals / count).tolist())
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("actor", "pair", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--distill-lr", type=float, default=3e-4)
    p.add_argument("--distill", type=int, default=0, help="Teacher windows before PPO")
    p.add_argument("--seed", type=int, default=712)
    for name, default in {
        "games": 8,
        "horizon": 32,
        "batch": 64,
        "epochs": 2,
        "updates": 32,
        "channels": 64,
        "blocks": 3,
        "save_every": 16,
    }.items():
        p.add_argument("--" + name.replace("_", "-"), type=int, default=default)
    a = p.parse_args()
    if (
        min(
            a.games,
            a.horizon,
            a.batch,
            a.epochs,
            a.channels,
            a.blocks,
            a.save_every,
            a.lr,
            a.distill_lr,
        )
        <= 0
        or min(a.distill, a.updates) < 0
        or not (a.updates or a.distill)
    ):
        p.error("Positive sizes and at least one training window required")
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error(
            "CUDA unavailable. Check the driver and Torch build or explicitly use --device cpu"
        )
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    teacher = V3(a.actor, a.pair, a.device)
    spec, config = teacher.spec, teacher.config
    if a.distill:
        if a.channels % config.norm_groups:
            p.error("Student width must be divisible by norm_groups")
        config = msgspec.structs.replace(
            config,
            channels=a.channels,
            blocks=a.blocks,
            card_embed=a.channels,
            value_hidden=2 * a.channels,
        )
        model = student(spec, config, a.device, a.seed)
    else:
        # V3 normally freezes these for the separate head-only experiment.
        model = teacher
        model.actor.requires_grad_(True)
        model.critic.requires_grad_(True)
    a.out.mkdir(parents=True, exist_ok=False)
    info = {
        "args": vars(a),
        "source": digest(a.actor / "actor.safetensors"),
        "critic": digest(a.pair / "critic.safetensors"),
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name() if a.device == "cuda" else "cpu",
        "actor_parameters": sum(x.numel() for x in model.actor.parameters()),
    }
    (a.out / "run.json").write_text(json.dumps(info, default=str, indent=2))
    for phase, windows, lr in (
        ("distill", a.distill, a.distill_lr),
        ("ppo", a.updates, a.lr),
    ):
        if not windows:
            continue
        imitate = phase == "distill"
        optimizer = torch.optim.Adam(
            [*model.actor.parameters(), *model.critic.parameters()], lr=lr
        )
        # Keep battles alive across windows. Start fresh at the teacher/student boundary.
        pool = Pool(a.games, a.seed + (1000000 if imitate else 0))
        try:
            with (a.out / f"{phase}.jsonl").open("x") as log:
                for n in range(1, windows + 1):
                    start = time.monotonic()
                    rows = pool.collect(
                        teacher if imitate else model, a.horizon, cache_features=False
                    )
                    collected = time.monotonic()
                    stats = update(model, rows, optimizer, a, imitate)
                    stats.update(
                        choice_rows=int((rows[0].mask.sum(1) > 1).sum()),
                        phase=phase,
                        window=n,
                        decisions=2 * a.games * a.horizon,
                        rollout_s=collected - start,
                        update_s=time.monotonic() - collected,
                        peak_bytes=torch.cuda.max_memory_allocated()
                        if a.device == "cuda"
                        else 0,
                    )
                    del rows
                    line = json.dumps(stats, allow_nan=False)
                    print(line, file=log, flush=True)
                    print(line, flush=True)
                    if n % a.save_every == 0 or n == windows:
                        save(model, spec, config, a.actor, a.out / f"{phase}-{n}")
        finally:
            pool.close()


if __name__ == "__main__":
    main()
