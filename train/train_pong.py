"""Pong: an NCA controls the right paddle, reading out a y-coordinate along the
right edge. Supervision is the analytic intercept of the ball with the paddle
plane (including reflections off top/bottom/left walls), so the model is pushed
to anticipate the trajectory rather than just track the ball.

Geometry: x in [-1, 1] left->right, y in [-1, 1] top->bottom.
Ball bounces off top/bottom (|y| = YLIM) and the left wall (x = -XLIM).
The paddle lives on the plane x = PADDLE_X and moves in y.
"""
from __future__ import annotations

import argparse
import json
import random

import torch
import torch.nn.functional as F

from nca_common import GameNCA, NCAConfig, pick_device, save_checkpoint

XLIM = 0.95
YLIM = 0.95
PADDLE_X = 0.88
PADDLE_HALF = 0.18
BALL_TOL = 0.07
PADDLE_SPEED = 0.06
VY_MAX = 0.035        # overridden by --vy-max; >PADDLE_SPEED forces anticipation
URGENCY_T0 = 14.0     # ticks-to-arrival where supervision pressure ramps up
URGENCY_TAU = 4.0


def make_grid(height: int, width: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    y = torch.linspace(-1.0, 1.0, height, device=device)
    x = torch.linspace(-1.0, 1.0, width, device=device)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return xx[None], yy[None]


def new_game(batch: int, device: torch.device) -> dict[str, torch.Tensor]:
    ball_x = torch.rand(batch, device=device) * 0.6 - 0.9   # spawn on the left
    ball_y = torch.rand(batch, device=device) * 1.4 - 0.7
    vx = torch.rand(batch, device=device) * 0.020 + 0.025   # heading right
    vy = (torch.rand(batch, device=device) * 2 - 1) * VY_MAX
    paddle_y = torch.rand(batch, device=device) * 1.2 - 0.6
    zeros = torch.zeros(batch, device=device)
    return {"ball_x": ball_x, "ball_y": ball_y, "vx": vx, "vy": vy,
            "paddle_y": paddle_y, "hits": zeros, "misses": zeros}


def reset_where(game: dict[str, torch.Tensor], mask: torch.Tensor) -> dict[str, torch.Tensor]:
    fresh = new_game(mask.shape[0], mask.device)
    out = {}
    for key in ["ball_x", "ball_y", "vx", "vy", "paddle_y"]:
        out[key] = torch.where(mask, fresh[key], game[key])
    out["hits"] = game["hits"]
    out["misses"] = game["misses"]
    return out


def render_game(game: dict[str, torch.Tensor], height: int, width: int, device: torch.device) -> torch.Tensor:
    xx, yy = make_grid(height, width, device)
    bx = game["ball_x"][:, None, None]
    by = game["ball_y"][:, None, None]
    py = game["paddle_y"][:, None, None]
    ball = torch.exp(-((xx - bx).square() + (yy - by).square()) / (2.0 * 0.07**2))
    paddle_y = torch.sigmoid((PADDLE_HALF - (yy - py).abs()) / 0.018)
    paddle_x = torch.exp(-((xx - PADDLE_X).square()) / (2.0 * 0.02**2))
    paddle = paddle_x * paddle_y
    walls = (torch.exp(-((yy + 1.0).abs()) / 0.02)
             + torch.exp(-((yy - 1.0).abs()) / 0.02)
             + torch.exp(-((xx + 1.0).abs()) / 0.02)).expand(bx.shape[0], height, width)
    return torch.stack([ball.clamp(0, 1), paddle.clamp(0, 1), walls.clamp(0, 1)], dim=1)


def edge_readout(state: torch.Tensor, channel: int, temperature: float = 0.16) -> tuple[torch.Tensor, torch.Tensor]:
    """Read brightness along the rightmost columns -> soft y coordinate."""
    action_map = state[:, channel]
    batch, height, width = action_map.shape
    x0 = int(round(0.85 * width))
    region = action_map[:, :, x0:]
    logits = torch.logsumexp(region / 0.25, dim=2) * 0.25  # [batch, height]
    probs = F.softmax(logits / temperature, dim=1)
    coords = torch.linspace(-1.0, 1.0, height, device=state.device)
    coord = (probs * coords[None]).sum(dim=1)
    return coord, logits


def gaussian_targets(target_y: torch.Tensor, height: int, sigma: float = 0.08) -> torch.Tensor:
    coords = torch.linspace(-1.0, 1.0, height, device=target_y.device)
    dist2 = (coords[None] - target_y[:, None]).square()
    target = torch.exp(-0.5 * dist2 / (sigma * sigma))
    return target / target.sum(dim=1, keepdim=True).clamp_min(1e-8)


def intercept(game: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Where the ball will cross the paddle plane, and in how many ticks.

    Accounts for one bounce off the left wall when moving left, and any number
    of top/bottom reflections (triangle-wave fold).
    """
    vx = game["vx"]
    dist = torch.where(vx > 0, PADDLE_X - game["ball_x"],
                       (game["ball_x"] + XLIM) + (PADDLE_X + XLIM))
    t = dist / vx.abs().clamp_min(1e-6)
    y_raw = game["ball_y"] + game["vy"] * t
    period = 4.0 * YLIM
    u = torch.remainder(y_raw + YLIM, period)
    y = torch.where(u <= 2.0 * YLIM, u - YLIM, 3.0 * YLIM - u)
    return y, t


def step_game(game: dict[str, torch.Tensor], action_y: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    move = torch.tanh((action_y - game["paddle_y"]) / 0.18) * PADDLE_SPEED
    paddle_y = (game["paddle_y"] + move).clamp(-0.82, 0.82)
    bx = game["ball_x"] + game["vx"]
    by = game["ball_y"] + game["vy"]
    vx, vy = game["vx"], game["vy"]
    # top/bottom bounce
    hi = by > YLIM
    lo = by < -YLIM
    by = torch.where(hi, 2 * YLIM - by, by)
    by = torch.where(lo, -2 * YLIM - by, by)
    vy = torch.where(hi | lo, -vy, vy)
    # left wall bounce
    lw = bx < -XLIM
    bx = torch.where(lw, -2 * XLIM - bx, bx)
    vx = torch.where(lw, -vx, vx)
    # paddle plane
    arrived = bx >= PADDLE_X
    hit = arrived & ((by - paddle_y).abs() <= PADDLE_HALF + BALL_TOL)
    miss = arrived & ~hit
    bx = torch.where(hit, 2 * PADDLE_X - bx, bx)
    vx = torch.where(hit, -vx, vx)
    next_game = {
        "ball_x": bx, "ball_y": by, "vx": vx, "vy": vy, "paddle_y": paddle_y,
        "hits": game["hits"] + hit.float(),
        "misses": game["misses"] + miss.float(),
    }
    return reset_where(next_game, miss), miss


@torch.no_grad()
def evaluate(model: GameNCA, args: argparse.Namespace, device: torch.device,
             nca_steps: int | None = None) -> dict[str, float]:
    model.eval()
    steps = nca_steps if nca_steps is not None else args.nca_steps
    game = new_game(args.eval_episodes, device)
    state = model.seed(args.eval_episodes, args.height, args.width, device)
    err_now, err_icpt, n_obs = 0.0, 0.0, 0
    for _ in range(args.eval_steps):
        obs = render_game(game, args.height, args.width, device)
        state = model(state, obs, steps)
        action_y, _ = edge_readout(state, model.cfg.action_channel)
        icpt_y, t = intercept(game)
        close = t < 14
        if close.any():
            err_now += float((action_y - game["ball_y"]).abs()[close].sum().cpu())
            err_icpt += float((action_y - icpt_y).abs()[close].sum().cpu())
            n_obs += int(close.sum().cpu())
        game, missed = step_game(game, action_y)
        if missed.any():
            fresh = model.seed(args.eval_episodes, args.height, args.width, device)
            state = torch.where(missed[:, None, None, None], fresh, state)
    events = (game["hits"] + game["misses"]).sum().clamp_min(1.0)
    return {
        "hits": float(game["hits"].sum().cpu()),
        "misses": float(game["misses"].sum().cpu()),
        "hit_rate": float((game["hits"].sum() / events).cpu()),
        "err_vs_ball": err_now / max(n_obs, 1),
        "err_vs_intercept": err_icpt / max(n_obs, 1),
    }


def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    cfg = NCAConfig(state_channels=args.state_channels, hidden_channels=args.hidden_channels,
                    update_rate=args.update_rate)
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
            action_y, logits = edge_readout(state, cfg.action_channel)
            icpt_y, t = intercept(game)
            target_dist = gaussian_targets(icpt_y, args.height)
            axis_loss = -(target_dist * F.log_softmax(logits, dim=1)).sum(dim=1)
            track_loss = F.smooth_l1_loss(action_y, icpt_y, reduction="none")
            urgency = 0.4 + 1.6 * torch.sigmoid((URGENCY_T0 - t) / URGENCY_TAU)
            total_loss = total_loss + (0.7 * axis_loss + track_loss * urgency).mean()
            total_err = total_err + (action_y - icpt_y).abs().mean().detach()
            game, missed = step_game(game, action_y)
            if missed.any():
                fresh = model.seed(args.batch_size, args.height, args.width, device)
                state = torch.where(missed[:, None, None, None], fresh, state)

        loss = total_loss / unroll + state.square().mean() * 2e-5
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == 1 or step % args.log_every == 0:
            metrics = evaluate(model, args, device)
            metrics.update({"step": step, "loss": float(loss.detach().cpu()),
                            "icpt_error": float((total_err / unroll).cpu())})
            print(json.dumps(metrics), flush=True)

    save_checkpoint(model, args.out)
    print(f"saved {args.out}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--height", type=int, default=32)
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--state-channels", type=int, default=16)
    p.add_argument("--hidden-channels", type=int, default=96)
    p.add_argument("--update-rate", type=float, default=0.5)
    p.add_argument("--nca-steps", type=int, default=3)
    p.add_argument("--unroll-min", type=int, default=8)
    p.add_argument("--unroll-max", type=int, default=14)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-episodes", type=int, default=64)
    p.add_argument("--eval-steps", type=int, default=200)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    p.add_argument("--vy-max", type=float, default=0.035)
    p.add_argument("--urgency-t0", type=float, default=14.0)
    p.add_argument("--urgency-tau", type=float, default=4.0)
    p.add_argument("--out", default="../results/pong.pt")
    args = p.parse_args()
    global VY_MAX, URGENCY_T0, URGENCY_TAU
    VY_MAX = args.vy_max
    URGENCY_T0 = args.urgency_t0
    URGENCY_TAU = args.urgency_tau
    train(args)


if __name__ == "__main__":
    main()
