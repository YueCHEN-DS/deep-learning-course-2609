"""Portable actor export and durable metadata; no training dependencies at inference."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn

ASSET_ORDER = ["QQQ", "SPY", "IWM", "IEF", "TLT", "GLD", "SHY", "CASH"]
OBS_DIM = 35


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".json-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(value, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def make_actor():
    return nn.Sequential(nn.Linear(35, 32), nn.Tanh(), nn.Linear(32, 32),
                         nn.Tanh(), nn.Linear(32, 8))


def logits_to_weights(logits):
    values = np.clip(np.asarray(logits, dtype=np.float64), -8.0, 8.0)
    if values.shape[-1] != 8 or not np.isfinite(values).all():
        raise ValueError("Expected eight finite action logits")
    values = np.exp(values - np.max(values, axis=-1, keepdims=True))
    return values / values.sum(axis=-1, keepdims=True)


def export_actor(model, directory, obs_mean, obs_scale):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    actor = make_actor()
    source = model.policy.mlp_extractor.policy_net.state_dict()
    state = {key: value.detach().cpu().clone() for key, value in source.items()}
    state.update({"4.weight": model.policy.action_net.weight.detach().cpu().clone(),
                  "4.bias": model.policy.action_net.bias.detach().cpu().clone()})
    actor.load_state_dict(state, strict=True)
    torch.save(actor.state_dict(), directory / "actor.pt")
    atomic_json(directory / "policy.json", {
        "schema_version": 1, "obs_dim": OBS_DIM, "asset_order": ASSET_ORDER,
        "net_arch": [32, 32], "activation": "tanh", "action_clip": [-8, 8],
        "obs_mean": np.asarray(obs_mean, dtype=float).tolist(),
        "obs_scale": np.asarray(obs_scale, dtype=float).tolist(),
    })
    return directory


class FrozenActor:
    def __init__(self, directory):
        directory = Path(directory)
        spec = json.loads((directory / "policy.json").read_text())
        if (spec.get("schema_version") != 1 or spec.get("obs_dim") != 35
                or spec.get("asset_order") != ASSET_ORDER or spec.get("net_arch") != [32, 32]):
            raise ValueError("Incompatible RL actor configuration")
        self.mean = np.asarray(spec["obs_mean"], dtype=np.float32)
        self.scale = np.asarray(spec["obs_scale"], dtype=np.float32)
        if (self.mean.shape != (35,) or self.scale.shape != (35,)
                or not np.isfinite(self.mean).all() or not np.isfinite(self.scale).all()
                or np.any(self.scale <= 0)):
            raise ValueError("Invalid observation normalizer")
        self.actor = make_actor()
        self.actor.load_state_dict(torch.load(directory / "actor.pt", map_location="cpu", weights_only=True))
        self.actor.eval()

    def __call__(self, observation):
        obs = np.asarray(observation, dtype=np.float32)
        if obs.shape[-1] != 35 or not np.isfinite(obs).all():
            raise ValueError("Expected finite 35-dimensional observations")
        normalized = np.clip((obs - self.mean) / self.scale, -10, 10)
        with torch.inference_mode():
            logits = self.actor(torch.from_numpy(normalized)).numpy()
        return logits_to_weights(logits)


def load_actor(directory):
    return FrozenActor(directory)
