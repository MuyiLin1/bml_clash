"""Load V3 directly. Keep its shared trunk frozen and update its actual policy head."""

import hashlib
import json
from pathlib import Path

import msgspec
import numpy as np
import torch
from royalelearn import config as cfg
from royalelearn.api.policy import ObsBatch
from royalelearn.api.rollout import EnvSpec
from royalelearn.learn.nets import ValueHead, build_actor
from safetensors.torch import load_file, save_file

HOG = [
    "HogRider",
    "Musketeer",
    "Cannon",
    "IceGolemite",
    "IceSpirits",
    "Skeletons",
    "Fireball",
    "Log",
]


def batch(rows, device):
    def stack(key):
        return torch.as_tensor(np.stack([x[key] for x in rows]), device=device)

    return ObsBatch(
        stack("spatial").float(),
        stack("mask_planes").float(),
        stack("vector").float(),
        stack("action_mask").bool(),
    )


def subset(obs, indices):
    return ObsBatch(*(None if x is None else x[indices] for x in obs))


def distribution(head, features, obs):
    return head(features, obs).masked_fill(~obs.mask, -1.0e9).log_softmax(-1)


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


class V3:
    def __init__(self, actor_dir, pair, device):
        self.source = Path(actor_dir)
        self.pair = Path(pair)
        self.device = device
        weights = self.source / "actor.safetensors"
        if digest(weights) != digest(self.pair / "actor.safetensors"):
            raise ValueError("Critic checkpoint does not match this actor export")
        record = json.loads((self.source / "policy.json").read_text())
        spec = msgspec.convert(record["env_spec"], EnvSpec)
        config = msgspec.convert(record["net"], cfg.NetConfig)
        if config.separate_trunks or config.autocast_dtype != "float32":
            raise ValueError("Requires shared-trunk float32 V3")
        self.spec, self.config = spec, config
        self.actor = build_actor(spec, config)
        self.critic = ValueHead(spec, config)
        self.actor.load_state_dict(
            {k.removeprefix("actor."): v for k, v in load_file(weights).items()}
        )
        self.critic.load_state_dict(
            {
                k.removeprefix("value_head."): v
                for k, v in load_file(self.pair / "critic.safetensors").items()
            }
        )
        self.actor.to(device).eval()
        self.actor.trunk.requires_grad_(False)
        self.critic.to(device).eval().requires_grad_(False)

    def export(self, path):
        """Use a fresh directory. Preserve the original RoyaleLearn policy format."""
        path.mkdir()
        for name in ("policy.json", "environment.json"):
            (path / name).write_bytes((self.source / name).read_bytes())
        save_file(
            {
                "actor." + k: v.detach().cpu().contiguous()
                for k, v in self.actor.state_dict().items()
            },
            path / "actor.safetensors",
        )


def demonstrations(folder, count, seed, device):
    """Sample exact Hog decks only. Never train on the other seat's deck."""
    folder = Path(folder)
    info = json.loads((folder / "manifest.json").read_text())["context"]
    names = info["card_names"]
    if (len(names), info["n_actions"], info["vector_size"]) != (145, 2305, 1783):
        raise ValueError("Expected V3 base-form demonstrations")
    hog = [names.index(name) for name in HOG]
    rng = np.random.default_rng(seed)
    files = sorted(folder.glob("part-*.npz"))
    rows = []
    labels = []
    for index in rng.permutation(len(files)):
        with np.load(files[index], allow_pickle=False) as f:
            vectors = f["vector"]
            deck = vectors[:, 1183:1328]
            matches = np.flatnonzero(
                (deck[:, hog].sum(1) == 8) & (deck.sum(1) == 8) & (f["weight"] > 0)
            )
            if not len(matches):
                continue
            ids = rng.permutation(matches)[: count - len(rows)]
            masks = np.unpackbits(f["mask"][ids], axis=1, count=2305, bitorder="little")
            spatial = f["spatial"][ids].astype(np.float32) / 1000
            for j, (i, action) in enumerate(zip(ids, f["action"][ids])):
                if not masks[j, action] or not masks[j, 0]:
                    raise ValueError("Invalid demonstration mask")
                rows.append(
                    {
                        "vector": vectors[i],
                        "spatial": spatial[j],
                        "action_mask": masks[j],
                        "mask_planes": masks[j, 1:].reshape(4, 32, 18),
                    }
                )
                labels.append(int(action))
        if len(rows) == count:
            return batch(rows, device), torch.tensor(labels, device=device)
    raise ValueError("Too few matching Hog 2.6 rows")
