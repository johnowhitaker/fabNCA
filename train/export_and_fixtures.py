"""Export trained checkpoints to web/weights/*.json plus numeric parity fixtures.

The fixture runs the model deterministically (update_rate=1, zero-noise seed)
for a few steps on a fixed observation; web/test_parity.js must reproduce the
final state to ~1e-4.
"""
from __future__ import annotations

import json
import os
import sys

import torch

from nca_common import load_checkpoint, export_weights_json

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "web", "weights")


def make_fixture(model, height: int, width: int, steps: int = 5) -> dict:
    cfg = model.cfg
    torch.manual_seed(123)
    obs = torch.rand(1, cfg.obs_channels, height, width)
    state = torch.zeros(1, cfg.state_channels, height, width)
    state[:, 0] = 1.0
    old_rate = cfg.update_rate
    cfg.update_rate = 1.0
    with torch.no_grad():
        out = model(state, obs, steps)
    cfg.update_rate = old_rate
    return {
        "height": height, "width": width, "steps": steps,
        "obs": obs[0].reshape(-1).tolist(),
        "expected": out[0].reshape(-1).tolist(),
    }


def main() -> None:
    device = torch.device("cpu")
    jobs = []
    for name, hw in [("catch", (32, 48)), ("pong", (32, 48)), ("pong_hard", (32, 48)), ("maze", (33, 33))]:
        path = os.path.join(os.path.dirname(__file__), "..", "results", f"{name}.pt")
        if os.path.exists(path):
            jobs.append((name, path, hw))
        else:
            print(f"skipping {name}: {path} not found")
    os.makedirs(OUT_DIR, exist_ok=True)
    for name, path, (h, w) in jobs:
        model = load_checkpoint(path, device)
        json_path = os.path.join(OUT_DIR, f"{name}.json")
        export_weights_json(model, json_path)
        # .js wrapper so the article works from file:// without fetch
        with open(json_path) as f:
            blob = f.read()
        with open(os.path.join(OUT_DIR, f"{name}.weights.js"), "w") as f:
            f.write(f'window.NCA_WEIGHTS = window.NCA_WEIGHTS || {{}};\nwindow.NCA_WEIGHTS["{name}"] = {blob};\n')
        fixture = make_fixture(model, h, w)
        with open(os.path.join(OUT_DIR, f"{name}_fixture.json"), "w") as f:
            json.dump(fixture, f)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"exported {name}: {n_params} params, grid fixture {h}x{w}")


if __name__ == "__main__":
    main()
