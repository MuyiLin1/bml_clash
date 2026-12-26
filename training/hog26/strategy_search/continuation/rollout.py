"""Synchronized self-play with a frozen opponent for each rollout."""

import numpy as np
import torch
from royalegym import make_env
from royalelearn.rewards import default_potential_reward

from .model import HOG, batch, distribution

GAMMA = 0.999


def advantages(rewards, values, done, discount=GAMMA, lam=0.95):
    """Back up actual rewards. A rollout boundary bootstraps, a game end does not."""
    result = torch.zeros_like(rewards)
    carry = torch.zeros_like(rewards[-1])
    for t in reversed(range(len(rewards))):
        continuation = discount * (~done[t]).float()
        delta = rewards[t] + continuation * values[t + 1] - values[t]
        carry = delta + continuation * lam * carry
        result[t] = carry
    return result


class Pool:
    def __init__(self, size, seed):
        self.envs = []
        self.rows = []
        self.seed = seed
        self.episode = 0
        self.rng = np.random.default_rng(seed)
        for _ in range(size):
            reward = default_potential_reward()
            reward.set_gamma(GAMMA)
            env = make_env(deck=HOG, reward=reward)
            self.envs.append(env)
            self.rows.append(self.reset(env))

    def reset(self, env):
        self.episode += 1
        return env.reset(seed=self.seed + self.episode)[0]

    def close(self):
        for env in self.envs:
            env.close()

    @torch.no_grad()
    def collect(self, model, horizon, *, cache_features=True):
        """Batch both seats, sample actions, step the games, then compute GAE."""
        data, features, logs, actions, values, rewards, done = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        for t in range(horizon + 1):
            rows = [row[seat] for row in self.rows for seat in ("blue", "red")]
            obs = batch(rows, model.device)
            hidden = model.actor.trunk(obs)
            values.append(model.critic(hidden, obs))
            if t == horizon:
                break
            log = distribution(model.actor.head, hidden, obs)
            u = torch.as_tensor(self.rng.random(len(rows)), device=model.device)
            draws = (log.exp().double().cumsum(1) > u[:, None]).long()
            if not draws[:, -1].all():
                draws = (log.double().softmax(1).cumsum(1) > u[:, None]).long()
            chosen = draws.argmax(1)
            plays = chosen.tolist()
            step_rewards, finished = [], []
            for i, env in enumerate(self.envs):
                nxt, reward, terminated, truncated, _ = env.step(
                    {"blue": plays[2 * i], "red": plays[2 * i + 1]}
                )
                if any(truncated.values()):
                    raise RuntimeError("Unexpected game truncation")
                end = any(terminated.values())
                self.rows[i] = self.reset(env) if end else nxt
                step_rewards.extend([reward["blue"], reward["red"]])
                finished.extend([end, end])
            data.extend(rows)
            if cache_features:
                features.append(hidden)
            logs.append(log)
            actions.append(chosen)
            rewards.append(step_rewards)
            done.append(finished)
        adv = advantages(
            torch.tensor(rewards, device=model.device),
            torch.stack(values),
            torch.tensor(done, device=model.device),
        )
        return (
            batch(data, model.device),
            torch.cat(features) if cache_features else torch.cat(values[:-1]),
            torch.cat(logs),
            torch.cat(actions),
            adv.flatten(),
        )
