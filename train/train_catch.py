"""Catch task from training_nca.md, refactored onto nca_common."""
from __future__ import annotations

import argparse
import json
import random

import torch
import torch.nn.functional as F

from nca_common import GameNCA, NCAConfig, pick_device, save_checkpoint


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
            print(json.dumps(metrics), flush=True)

    save_checkpoint(model, args.out)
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
    p.add_argument("--out", default="../results/catch.pt")
    train(p.parse_args())


if __name__ == "__main__":
    main()
