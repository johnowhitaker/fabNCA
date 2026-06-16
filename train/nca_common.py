"""Shared NCA model code, adapted from training_nca.md.

Differences from the gist version:
- padding mode is configurable (default "replicate" — these tasks have walls,
  and clamp-to-edge is what the JS runtime implements)
- weight export helper for the browser runtime
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict

import torch
from torch import nn
import torch.nn.functional as F


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


@dataclass
class NCAConfig:
    state_channels: int = 16
    obs_channels: int = 3
    hidden_channels: int = 96
    update_rate: float = 0.5
    delta_scale: float = 0.1
    action_channel: int = 1
    seed_noise: float = 0.01
    padding: str = "replicate"


class GameNCA(nn.Module):
    def __init__(self, cfg: NCAConfig):
        super().__init__()
        self.cfg = cfg
        filters = torch.stack(
            [
                torch.tensor([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]),
                torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0,
                torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]) / 8.0,
                torch.tensor([[1.0, 2.0, 1.0], [2.0, -12.0, 2.0], [1.0, 2.0, 1.0]]) / 16.0,
            ]
        ).float()
        self.register_buffer("filters", filters)
        perceived = (cfg.state_channels + cfg.obs_channels) * len(filters)
        self.w1 = nn.Conv2d(perceived, cfg.hidden_channels, 1)
        self.w2 = nn.Conv2d(cfg.hidden_channels, cfg.state_channels, 1, bias=False)
        nn.init.zeros_(self.w2.weight)

    def seed(self, batch: int, height: int, width: int, device: torch.device) -> torch.Tensor:
        state = torch.zeros(batch, self.cfg.state_channels, height, width, device=device)
        state[:, 0] = 1.0
        state[:, 1:] = self.cfg.seed_noise * torch.randn_like(state[:, 1:])
        return state

    def perceive(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        y = x.reshape(batch * channels, 1, height, width)
        y = F.pad(y, (1, 1, 1, 1), mode=self.cfg.padding)
        y = F.conv2d(y, self.filters[:, None])
        return y.reshape(batch, channels * self.filters.shape[0], height, width)

    def step(self, state: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        x = torch.cat([state, obs], dim=1)
        delta = self.w2(F.relu(self.w1(self.perceive(x))))
        delta = torch.tanh(delta) * self.cfg.delta_scale
        if self.cfg.update_rate < 1.0:
            mask = torch.rand(state.shape[0], 1, state.shape[2], state.shape[3], device=state.device)
            delta = delta * (mask < self.cfg.update_rate)
        return state + delta

    def forward(self, state: torch.Tensor, obs: torch.Tensor, steps: int) -> torch.Tensor:
        for _ in range(steps):
            state = self.step(state, obs)
        return state


def save_checkpoint(model: GameNCA, path: str) -> None:
    torch.save({"model": model.state_dict(), "config": asdict(model.cfg)}, path)


def load_checkpoint(path: str, device: torch.device) -> GameNCA:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = GameNCA(NCAConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def export_weights_json(model: GameNCA, path: str, extra: dict | None = None) -> None:
    """Export weights for the browser runtime as plain JSON."""
    out = {
        "config": asdict(model.cfg),
        "w1_weight": model.w1.weight.detach().cpu().reshape(model.w1.out_channels, -1).tolist(),
        "w1_bias": model.w1.bias.detach().cpu().tolist(),
        "w2_weight": model.w2.weight.detach().cpu().reshape(model.w2.out_channels, -1).tolist(),
    }
    if extra:
        out.update(extra)
    with open(path, "w") as f:
        json.dump(out, f)
