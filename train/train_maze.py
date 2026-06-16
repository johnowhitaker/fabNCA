"""Maze-solving NCA: observe walls + goal, grow a value field through corridors.

Target field: V = max(0, 1 - geodesic_dist / DIST_SCALE)  (0 on walls).
A greedy agent that walks uphill on the NCA's value channel solves the maze.

Training runs the NCA on static observations for a random number of steps and
applies a masked regression loss at two checkpoints (mid + late) so the field
forms quickly and then stays put.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from nca_common import GameNCA, NCAConfig, pick_device, save_checkpoint

DIST_SCALE = 120.0


def gen_maze(m: int, rng: random.Random, braid_p: float = 0.12) -> np.ndarray:
    """Recursive-backtracker maze on an m x m cell lattice -> (2m+1)^2 wall grid."""
    size = 2 * m + 1
    walls = np.ones((size, size), dtype=np.float32)
    visited = np.zeros((m, m), dtype=bool)
    stack = [(rng.randrange(m), rng.randrange(m))]
    visited[stack[0]] = True
    walls[2 * stack[0][0] + 1, 2 * stack[0][1] + 1] = 0
    while stack:
        r, c = stack[-1]
        nbrs = [(r + dr, c + dc, dr, dc) for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0))
                if 0 <= r + dr < m and 0 <= c + dc < m and not visited[r + dr, c + dc]]
        if not nbrs:
            stack.pop()
            continue
        nr, nc, dr, dc = rng.choice(nbrs)
        visited[nr, nc] = True
        walls[2 * r + 1 + dr, 2 * c + 1 + dc] = 0
        walls[2 * nr + 1, 2 * nc + 1] = 0
        stack.append((nr, nc))
    # braid: knock out some interior walls separating two corridors
    for y in range(1, size - 1):
        for x in range(1, size - 1):
            if walls[y, x] == 1 and rng.random() < braid_p:
                if (walls[y - 1, x] == 0 and walls[y + 1, x] == 0) or \
                   (walls[y, x - 1] == 0 and walls[y, x + 1] == 0):
                    walls[y, x] = 0
    return walls


def bfs_dist(walls: np.ndarray, goal: tuple[int, int]) -> np.ndarray:
    h, w = walls.shape
    dist = np.full((h, w), np.inf, dtype=np.float32)
    dist[goal] = 0
    q = deque([goal])
    while q:
        y, x = q.popleft()
        d = dist[y, x] + 1
        for ny, nx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
            if 0 <= ny < h and 0 <= nx < w and walls[ny, nx] == 0 and d < dist[ny, nx]:
                dist[ny, nx] = d
                q.append((ny, nx))
    return dist


def make_sample(m: int, rng: random.Random) -> dict[str, np.ndarray]:
    walls = gen_maze(m, rng)
    free = np.argwhere(walls == 0)
    goal = tuple(free[rng.randrange(len(free))])
    dist = bfs_dist(walls, goal)
    target = np.clip(1.0 - dist / DIST_SCALE, 0.0, 1.0)
    target[walls == 1] = 0.0
    goal_map = np.zeros_like(walls)
    goal_map[goal] = 1.0
    return {"walls": walls, "goal": goal_map, "target": target.astype(np.float32),
            "dist": dist, "goal_yx": np.array(goal)}


def build_pool(n: int, m: int, seed: int) -> list[dict[str, np.ndarray]]:
    rng = random.Random(seed)
    return [make_sample(m, rng) for _ in range(n)]


def batch_obs(samples: list[dict[str, np.ndarray]], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    walls = torch.from_numpy(np.stack([s["walls"] for s in samples])).to(device)
    goal = torch.from_numpy(np.stack([s["goal"] for s in samples])).to(device)
    target = torch.from_numpy(np.stack([s["target"] for s in samples])).to(device)
    obs = torch.stack([walls, goal], dim=1)
    return obs, target, walls


def field_loss(state: torch.Tensor, target: torch.Tensor, walls: torch.Tensor, channel: int) -> torch.Tensor:
    pred = state[:, channel]
    weight = torch.where(walls > 0.5, 0.5, 0.25 + target)  # emphasise near-goal cells
    return (weight * (pred - target).square()).mean()


def greedy_solve(value: np.ndarray, walls: np.ndarray, start: tuple[int, int],
                 goal: tuple[int, int], max_steps: int) -> tuple[bool, int]:
    h, w = walls.shape
    y, x = start
    visited_penalty = np.zeros((h, w), dtype=np.float32)
    for step in range(max_steps):
        if (y, x) == goal:
            return True, step
        best, by, bx = -1e9, y, x
        for ny, nx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
            if 0 <= ny < h and 0 <= nx < w and walls[ny, nx] == 0:
                v = value[ny, nx] - visited_penalty[ny, nx]
                if v > best:
                    best, by, bx = v, ny, nx
        visited_penalty[y, x] += 0.05  # discourage oscillation
        y, x = by, bx
    return (y, x) == goal, max_steps


@torch.no_grad()
def evaluate(model: GameNCA, pool: list[dict[str, np.ndarray]], device: torch.device,
             nca_steps: int, episodes: int, seed: int = 0) -> dict[str, float]:
    model.eval()
    rng = random.Random(seed)
    samples = [pool[rng.randrange(len(pool))] for _ in range(episodes)]
    obs, target, walls = batch_obs(samples, device)
    h, w = walls.shape[1:]
    state = model.seed(len(samples), h, w, device)
    state = model(state, obs, nca_steps)
    value = state[:, model.cfg.action_channel].cpu().numpy()
    field_err = float((state[:, model.cfg.action_channel] - target).abs()[walls == 0].mean().cpu())
    solved, n, eff = 0, 0, []
    for i, s in enumerate(samples):
        reach = np.argwhere(np.isfinite(s["dist"]) & (s["walls"] == 0) & (s["dist"] > 4))
        if len(reach) == 0:
            continue
        start = tuple(reach[rng.randrange(len(reach))])
        d_opt = int(s["dist"][start])
        ok, steps = greedy_solve(value[i], s["walls"], start, tuple(s["goal_yx"]), max_steps=4 * d_opt + 40)
        n += 1
        solved += int(ok)
        if ok:
            eff.append(d_opt / max(steps, 1))
    return {"solve_rate": solved / max(n, 1), "field_mae": field_err,
            "path_eff": float(np.mean(eff)) if eff else 0.0}


def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    cfg = NCAConfig(state_channels=args.state_channels, hidden_channels=args.hidden_channels,
                    obs_channels=2, update_rate=1.0)
    model = GameNCA(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)

    print("building maze pool...", flush=True)
    pool = build_pool(args.pool_size, args.maze_m, args.seed)
    eval_pool = build_pool(128, args.maze_m, args.seed + 999)
    h = w = 2 * args.maze_m + 1

    # Persistent state pool: without it the field is only ever trained from a
    # fresh seed and degrades badly past the training horizon (we measured
    # solve rate dropping 78% -> 20% between 96 and 320 steps). Entries carry
    # their evolved state across optimizer steps; a couple are reseeded with
    # fresh mazes each batch so young states stay in the mix.
    pool_n = args.state_pool
    pool_samples = [random.choice(pool) for _ in range(pool_n)]
    pool_states = model.seed(pool_n, h, w, device)

    for step in range(1, args.steps + 1):
        model.train()
        idx = random.sample(range(pool_n), args.batch_size)
        for j in idx[: args.pool_resets]:
            pool_samples[j] = random.choice(pool)
            pool_states[j] = model.seed(1, h, w, device)[0]
        samples = [pool_samples[j] for j in idx]
        obs, target, walls = batch_obs(samples, device)
        state = pool_states[idx].detach()
        t_mid = random.randint(args.mid_min, args.mid_max)
        t_late = t_mid + random.randint(args.extra_min, args.extra_max)
        state = model(state, obs, t_mid)
        loss_mid = field_loss(state, target, walls, cfg.action_channel)
        state = model(state, obs, t_late - t_mid)
        loss_late = field_loss(state, target, walls, cfg.action_channel)
        loss = 0.4 * loss_mid + 1.0 * loss_late + state.square().mean() * 1e-4
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            pool_states[idx] = state.detach()

        if step == 1 or step % args.log_every == 0:
            metrics = evaluate(model, eval_pool, device, nca_steps=args.eval_nca_steps, episodes=64)
            metrics.update({"step": step, "loss": float(loss.detach().cpu())})
            print(json.dumps(metrics), flush=True)

    save_checkpoint(model, args.out)
    print(f"saved {args.out}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--maze-m", type=int, default=16, help="maze cells per side; grid = 2m+1")
    p.add_argument("--pool-size", type=int, default=2000)
    p.add_argument("--state-pool", type=int, default=256)
    p.add_argument("--pool-resets", type=int, default=2)
    p.add_argument("--state-channels", type=int, default=16)
    p.add_argument("--hidden-channels", type=int, default=96)
    p.add_argument("--mid-min", type=int, default=36)
    p.add_argument("--mid-max", type=int, default=64)
    p.add_argument("--extra-min", type=int, default=16)
    p.add_argument("--extra-max", type=int, default=48)
    p.add_argument("--eval-nca-steps", type=int, default=96)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    p.add_argument("--out", default="../results/maze.pt")
    train(p.parse_args())


if __name__ == "__main__":
    main()
