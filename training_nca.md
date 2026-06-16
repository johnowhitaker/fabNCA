# Training Neural Cellular Automata

This is a standalone quick-start for training neural cellular automata (NCAs) that read pixels, grow hidden state, and expose one channel as an action or value field. It is written so a human or an AI agent can copy the ideas into a fresh codebase without needing any other files.

## The Core Idea

An NCA is a grid of tiny identical programs. Each cell stores a vector of state values. At every update, each cell reads a small neighborhood, applies the same neural network as every other cell, and adds a small delta to its state.

That makes it a spatial recurrent model:

- Local updates create global behavior through repeated communication.
- The hidden state persists over time.
- One or more channels can be interpreted as action maps, value fields, masks, or signals.
- The environment can provide read-only observation channels at every step.

The basic loop is:

```text
render observation pixels
run the NCA for a few local updates
read one channel as an action/value field
advance the task
train through the whole unroll
```

For a game controller, the NCA might read ball, paddle, and wall pixels, then brighten the place where the paddle should move. For a maze solver, it might read walls and the goal, then grow a value field through corridors.

## Minimal Architecture

A practical NCA has three parts.

### 1. State

Keep a tensor shaped:

```python
state: [batch, state_channels, height, width]
obs:   [batch, obs_channels, height, width]
```

The observation is supplied by the task and should be treated as read-only. The NCA updates only `state`.

### 2. Local Perception

Apply fixed local filters to every state and observation channel. A useful default set is:

- identity
- horizontal Sobel
- vertical Sobel
- Laplacian-like edge filter

These filters give each cell local measurements of "what is here?", "what changes left/right?", "what changes up/down?", and "am I on an edge?"

### 3. Shared Update Network

Run a small 1x1 MLP at every cell. This means every cell uses the same learned rule:

```python
perceived = perceive(concat(state, obs))
delta = conv1x1_2(relu(conv1x1_1(perceived)))
state = state + tanh(delta) * delta_scale
```

The final layer is usually initialized to zero, so the model starts as "do nothing" and learns a stable update gradually.

## Complete Worked Example

The following script trains a tiny NCA to play a differentiable "catch" game. A target falls from the top of the screen. The NCA sees target, paddle, and floor pixels. One state channel is read along the bottom edge as a soft x-coordinate, and the paddle moves toward that coordinate.

Save this as `train_toy_nca.py`:

```python
from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


def pick_device(name: str) -> torch.device:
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
        y = F.pad(y, (1, 1, 1, 1), mode="circular")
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


def make_grid(height: int, width: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    y = torch.linspace(-1.0, 1.0, height, device=device)
    x = torch.linspace(-1.0, 1.0, width, device=device)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return xx[None], yy[None]


def new_game(batch: int, device: torch.device) -> dict[str, torch.Tensor]:
    target_x = torch.rand(batch, device=device) * 1.7 - 0.85
    target_y = torch.rand(batch, device=device) * 0.35 - 1.0
    speed = torch.rand(batch, device=device) * 0.025 + 0.030
    paddle_x = torch.rand(batch, device=device) * 1.2 - 0.6
    zeros = torch.zeros(batch, device=device)
    return {"target_x": target_x, "target_y": target_y, "speed": speed, "paddle_x": paddle_x, "hits": zeros, "misses": zeros}


def reset_where(game: dict[str, torch.Tensor], mask: torch.Tensor, keep_score: bool = True) -> dict[str, torch.Tensor]:
    fresh = new_game(mask.shape[0], mask.device)
    out = {}
    for key in ["target_x", "target_y", "speed", "paddle_x"]:
        out[key] = torch.where(mask, fresh[key], game[key])
    out["hits"] = game["hits"] if keep_score else torch.where(mask, fresh["hits"], game["hits"])
    out["misses"] = game["misses"] if keep_score else torch.where(mask, fresh["misses"], game["misses"])
    return out


def render_game(game: dict[str, torch.Tensor], height: int, width: int, device: torch.device) -> torch.Tensor:
    xx, yy = make_grid(height, width, device)
    tx = game["target_x"][:, None, None]
    ty = game["target_y"][:, None, None]
    px = game["paddle_x"][:, None, None]
    target = torch.exp(-((xx - tx).square() + (yy - ty).square()) / (2.0 * 0.055**2))
    paddle_x = torch.sigmoid((0.18 - (xx - px).abs()) / 0.018)
    paddle_y = torch.exp(-((yy - 0.88).square()) / (2.0 * 0.018**2))
    paddle = paddle_x * paddle_y
    floor = torch.exp(-((yy - 0.98).abs()) / 0.025).expand_as(target)
    return torch.stack([target.clamp(0, 1), paddle.clamp(0, 1), floor.clamp(0, 1)], dim=1)


def axis_readout(state: torch.Tensor, channel: int, temperature: float = 0.16) -> tuple[torch.Tensor, torch.Tensor]:
    action_map = state[:, channel]
    batch, height, width = action_map.shape
    y0 = int(round(0.82 * height))
    region = action_map[:, y0:, :]
    logits = torch.logsumexp(region / 0.25, dim=1) * 0.25
    probs = F.softmax(logits / temperature, dim=1)
    coords = torch.linspace(-1.0, 1.0, width, device=state.device)
    coord = (probs * coords[None]).sum(dim=1)
    return coord, logits


def gaussian_targets(target_x: torch.Tensor, width: int, sigma: float = 0.08) -> torch.Tensor:
    coords = torch.linspace(-1.0, 1.0, width, device=target_x.device)
    dist2 = (coords[None] - target_x[:, None]).square()
    target = torch.exp(-0.5 * dist2 / (sigma * sigma))
    return target / target.sum(dim=1, keepdim=True).clamp_min(1e-8)


def step_game(game: dict[str, torch.Tensor], action_x: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    move = torch.tanh((action_x - game["paddle_x"]) / 0.18) * 0.060
    paddle_x = (game["paddle_x"] + move).clamp(-0.82, 0.82)
    target_y = game["target_y"] + game["speed"]
    landed = target_y >= 0.88
    hit = landed & ((game["target_x"] - paddle_x).abs() <= 0.18 + 0.055)
    miss = landed & ~hit
    next_game = {
        **game,
        "target_y": target_y,
        "paddle_x": paddle_x,
        "hits": game["hits"] + hit.float(),
        "misses": game["misses"] + miss.float(),
    }
    return reset_where(next_game, landed, keep_score=True), landed


@torch.no_grad()
def evaluate(model: GameNCA, args: argparse.Namespace, device: torch.device) -> dict[str, float]:
    model.eval()
    game = new_game(args.eval_episodes, device)
    state = model.seed(args.eval_episodes, args.height, args.width, device)
    for _ in range(args.eval_steps):
        obs = render_game(game, args.height, args.width, device)
        state = model(state, obs, args.nca_steps)
        action_x, _ = axis_readout(state, model.cfg.action_channel)
        game, landed = step_game(game, action_x)
        if landed.any():
            fresh = model.seed(args.eval_episodes, args.height, args.width, device)
            state = torch.where(landed[:, None, None, None], fresh, state)
    events = (game["hits"] + game["misses"]).sum().clamp_min(1.0)
    return {
        "hits": float(game["hits"].sum().cpu()),
        "misses": float(game["misses"].sum().cpu()),
        "hit_rate": float((game["hits"].sum() / events).cpu()),
    }


def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    cfg = NCAConfig(state_channels=args.state_channels, hidden_channels=args.hidden_channels)
    model = GameNCA(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    game = new_game(args.batch_size, device)
    state = model.seed(args.batch_size, args.height, args.width, device)

    for step in range(1, args.steps + 1):
        model.train()
        state = state.detach()
        game = {k: v.detach() for k, v in game.items()}
        unroll = random.randint(args.unroll_min, args.unroll_max)
        total_loss = torch.zeros((), device=device)
        total_err = torch.zeros((), device=device)

        for _ in range(unroll):
            obs = render_game(game, args.height, args.width, device)
            state = model(state, obs, args.nca_steps)
            action_x, logits = axis_readout(state, cfg.action_channel)
            target_dist = gaussian_targets(game["target_x"], args.width)
            axis_loss = -(target_dist * F.log_softmax(logits, dim=1)).sum(dim=1)
            track_loss = F.smooth_l1_loss(action_x, game["target_x"], reduction="none")
            urgency = 0.4 + 1.6 * torch.sigmoid((game["target_y"] - 0.1) * 5.0)
            total_loss = total_loss + (0.7 * axis_loss + track_loss * urgency).mean()
            total_err = total_err + (action_x - game["target_x"]).abs().mean().detach()
            game, landed = step_game(game, action_x)
            if landed.any():
                fresh = model.seed(args.batch_size, args.height, args.width, device)
                state = torch.where(landed[:, None, None, None], fresh, state)

        loss = total_loss / unroll + state.square().mean() * 2e-5
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == 1 or step % args.log_every == 0:
            metrics = evaluate(model, args, device)
            metrics.update({"step": step, "loss": float(loss.detach().cpu()), "coord_error": float((total_err / unroll).cpu())})
            print(json.dumps(metrics))

    torch.save({"model": model.state_dict(), "config": cfg.__dict__}, args.out)
    print(f"saved {args.out}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--height", type=int, default=32)
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--state-channels", type=int, default=16)
    p.add_argument("--hidden-channels", type=int, default=96)
    p.add_argument("--nca-steps", type=int, default=3)
    p.add_argument("--unroll-min", type=int, default=5)
    p.add_argument("--unroll-max", type=int, default=10)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--eval-episodes", type=int, default=64)
    p.add_argument("--eval-steps", type=int, default=160)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    p.add_argument("--out", default="toy_nca_catch.pt")
    train(p.parse_args())


if __name__ == "__main__":
    main()
```

Run a quick smoke test:

```bash
python train_toy_nca.py --steps 5 --eval-episodes 8 --eval-steps 80 --device cpu --out toy_smoke.pt
```

Run a more meaningful first experiment:

```bash
python train_toy_nca.py --steps 500 --device auto --out toy_catch.pt
```

The smoke test only checks that training, evaluation, and checkpointing work. The longer run should begin to move the paddle toward the target, but treat it as a baseline rather than a finished agent.

## How to Adapt the Example

To make a new NCA task, replace four pieces.

### 1. Observation Renderer

Write a function that maps the environment state to pixels:

```python
obs = torch.stack([object_pixels, agent_pixels, wall_pixels], dim=1)
```

Keep the channels simple. If a human cannot understand a channel visualization, the model probably does not need it yet.

### 2. Readout

Choose the simplest readout that can express the behavior:

- **Axis coordinate:** read brightness along an edge and soft-argmax to `x` or `y`.
- **Value field:** let an agent follow locally bright neighbors.
- **Mask:** threshold or sigmoid one channel into a spatial prediction.
- **Multiple fields:** only after one field is working.

The readout is part of the inductive bias. Pong becomes much easier if you read near the paddle edge; maze solving becomes easier if the output is a full value field.

### 3. Environment Step

Advance the task using the readout. If the environment resets, reset the NCA hidden state too.

```python
next_env, reset_mask = step_env(env, action)
fresh = model.seed(batch, height, width, device)
state = torch.where(reset_mask[:, None, None, None], fresh, state)
```

This is one of the easiest details to miss. If a game starts a new episode while the NCA keeps stale hidden waves, long-rollout performance often collapses.

### 4. Loss

Start with dense supervision, then add behavioral pressure.

Examples:

- Catch/Pong: cross-entropy against a Gaussian target distribution over the action axis, plus a tracking or miss penalty.
- Maze: value loss on the optimal path, wall penalty, and local direction cross-entropy.
- Flow field: value loss toward goals plus direction loss for local gradients.

Once the model learns the easy target, reduce the dense loss or make the environment harder.

## Training Recommendations

Start small:

- Grid: `32x48`, `40x64`, or similar.
- State channels: `12-18`.
- Hidden channels: `64-128`.
- NCA updates per environment tick: `2-5` for games.
- Delta scale: `0.05-0.15`.
- Stochastic update rate: `0.4-0.7` for controllers, `1.0` for deterministic propagation tasks.

Train through short unrolls:

- Use `5-15` environment steps per optimization step.
- Detach persistent state between optimizer steps.
- Reset a fraction of examples occasionally, or keep a pool of states at different ages.
- Log behavioral metrics, not only loss.

For long-range tasks:

- Increase the number of NCA updates with the required communication distance.
- Use a curriculum over size or difficulty.
- Evaluate larger or longer cases than the training snippets.

Save multiple checkpoints. Later is not always better.

## What to Measure

For a controller:

- hit rate or success rate
- first failure time
- mean coordinate error
- behavior under longer rollouts than training

For a value-field solver:

- solve rate
- path length / optimal path length
- robustness as grid size increases
- performance as a function of NCA update steps

For any NCA:

- activation magnitude
- blank or saturated output fields
- whether hidden state survives resets in an unwanted way

## Common Failure Modes

**The output channel is blank.**  
Increase dense supervision, lower learning rate only after checking gradients, and visualize the target distribution.

**The output channel saturates.**  
Lower `delta_scale`, add a small state L2 penalty, or reduce learning rate.

**The model tracks the target but behaves badly.**  
Your supervised target may not match the environment dynamics. Add a behavior-level loss or select checkpoints by actual success rate.

**Short rollouts work but long rollouts fail.**  
Check reset handling, hidden-state drift, and whether evaluation is much longer than training unrolls.

**Small mazes work but large mazes fail.**  
Increase propagation steps. A local automaton cannot transmit goal information farther than its update budget allows.

## Good First Experiments

- Change `update_rate` and compare stability.
- Double `state_channels` and see whether behavior improves or just becomes harder to train.
- Train with fewer dense targets and more behavior-level pressure.
- Add noise or randomized observations to test robustness.
- For maze-like tasks, plot solve rate against NCA update steps.
- Visualize every state channel during a rollout and look for waves, traces, and saturation.

The pattern is deliberately simple: render the world into channels, let a shared local rule grow a field, and make the behavior read out of that field as directly as possible.
