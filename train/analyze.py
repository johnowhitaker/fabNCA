"""Post-training analysis. Produces web/data.js with all figure data:

- pong: hit rate vs NCA steps/tick; readout error vs ball / vs intercept,
  binned by time-to-arrival (anticipation evidence)
- maze: solve rate vs NCA steps for three maze sizes; wavefront propagation
  (mean predicted value by geodesic distance at several times)
- training curves for all three tasks
"""
from __future__ import annotations

import argparse
import json
import os
import random

import numpy as np
import torch

from nca_common import load_checkpoint, pick_device
import train_pong as tp
import train_maze as tm

ROOT = os.path.join(os.path.dirname(__file__), "..")


@torch.no_grad()
def pong_steps_sweep(model, device, steps_list, episodes=128, rollout=300):
    out = []
    for s in steps_list:
        args = argparse.Namespace(nca_steps=s, height=32, width=48,
                                  eval_episodes=episodes, eval_steps=rollout)
        m = tp.evaluate(model, args, device, nca_steps=s)
        out.append({"nca_steps": s, **{k: round(v, 4) for k, v in m.items()}})
        print("pong steps", s, m["hit_rate"])
    return out


@torch.no_grad()
def pong_anticipation(model, device, nca_steps=3, episodes=128, rollout=400, nbins=12, tmax=48):
    """Bin |readout - ball_y| and |readout - intercept_y| by time to arrival."""
    model.eval()
    game = tp.new_game(episodes, device)
    state = model.seed(episodes, 32, 48, device)
    sums_ball = np.zeros(nbins)
    sums_icpt = np.zeros(nbins)
    counts = np.zeros(nbins)
    warmup = 30
    for tick in range(rollout):
        obs = tp.render_game(game, 32, 48, device)
        state = model(state, obs, nca_steps)
        action_y, _ = tp.edge_readout(state, model.cfg.action_channel)
        icpt_y, t = tp.intercept(game)
        if tick >= warmup:
            tb = (t.cpu().numpy() / (tmax / nbins)).astype(int)
            eb = (action_y - game["ball_y"]).abs().cpu().numpy()
            ei = (action_y - icpt_y).abs().cpu().numpy()
            for i in range(episodes):
                b = tb[i]
                if 0 <= b < nbins:
                    sums_ball[b] += eb[i]
                    sums_icpt[b] += ei[i]
                    counts[b] += 1
        game, missed = tp.step_game(game, action_y)
        if missed.any():
            fresh = model.seed(episodes, 32, 48, device)
            state = torch.where(missed[:, None, None, None], fresh, state)
    centers = [(i + 0.5) * tmax / nbins for i in range(nbins)]
    counts = np.maximum(counts, 1)
    return {
        "t_center": [round(c, 1) for c in centers],
        "err_ball": [round(v, 4) for v in (sums_ball / counts)],
        "err_intercept": [round(v, 4) for v in (sums_icpt / counts)],
        "n": counts.astype(int).tolist(),
    }


@torch.no_grad()
def maze_sweep(model, device, sizes_m, steps_list, episodes=64, seed=11):
    out = []
    for m in sizes_m:
        pool = tm.build_pool(episodes, m, seed + m)
        size = 2 * m + 1
        for s in steps_list:
            res = tm.evaluate(model, pool, device, nca_steps=s, episodes=episodes, seed=seed)
            out.append({"size": size, "nca_steps": s,
                        **{k: round(v, 4) for k, v in res.items()}})
            print("maze", size, "steps", s, res["solve_rate"])
    return out


@torch.no_grad()
def maze_wavefront(model, device, m=16, times=(8, 16, 32, 64, 96), episodes=48, seed=23):
    """Fraction of free cells whose steepest-uphill neighbor moves closer to the
    goal (by true geodesic distance), grouped by distance, at several times.
    This is the quantity a greedy agent actually depends on."""
    pool = tm.build_pool(episodes, m, seed)
    obs, target, walls = tm.batch_obs(pool, device)
    size = 2 * m + 1
    state = model.seed(episodes, size, size, device)
    dist = np.stack([s["dist"] for s in pool])
    free = np.stack([s["walls"] for s in pool]) == 0
    bins = np.arange(0, 130, 6)
    curves = {}
    done = 0
    for t in sorted(times):
        state = model(state, obs, t - done)
        done = t
        val = state[:, model.cfg.action_channel].cpu().numpy()
        ok = np.zeros_like(dist, dtype=bool)
        for b in range(episodes):
            v, d, fr = val[b], dist[b], free[b]
            for y in range(size):
                for x in range(size):
                    if not fr[y, x] or not np.isfinite(d[y, x]) or d[y, x] < 1:
                        continue
                    best, bd = -1e9, np.inf
                    for ny, nx in ((y+1, x), (y-1, x), (y, x+1), (y, x-1)):
                        if 0 <= ny < size and 0 <= nx < size and fr[ny, nx] and v[ny, nx] > best:
                            best, bd = v[ny, nx], d[ny, nx]
                    ok[b, y, x] = bd < d[y, x]
        ys = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            sel = free & (dist >= lo) & (dist < hi) & np.isfinite(dist) & (dist >= 1)
            ys.append(round(float(ok[sel].mean()), 4) if sel.sum() > 20 else None)
        curves[str(t)] = ys
    centers = [float((lo + hi) / 2) for lo, hi in zip(bins[:-1], bins[1:])]
    return {"dist_center": centers, "curves": curves}


@torch.no_grad()
def pong_blink(model, device, blink_lens=(0, 4, 8, 12, 16, 24), nca_steps=3,
               episodes=128, rollout=300):
    """Hide the ball from the observations for a stretch of each approach.

    The ball is blanked while 0 <= ball_x <= L * vx (i.e., for ~L ticks after
    crossing midfield moving right). Tests whether the hidden state carries the
    trajectory ballistically. Models never saw blinks in training.
    """
    model.eval()
    out = []
    for L in blink_lens:
        game = tp.new_game(episodes, device)
        state = model.seed(episodes, 32, 48, device)
        for _ in range(rollout):
            obs = tp.render_game(game, 32, 48, device)
            hide = (game["vx"] > 0) & (game["ball_x"] >= 0) & (game["ball_x"] <= L * game["vx"])
            obs[:, 0] = obs[:, 0] * (~hide)[:, None, None]
            state = model(state, obs, nca_steps)
            action_y, _ = tp.edge_readout(state, model.cfg.action_channel)
            game, missed = tp.step_game(game, action_y)
            if missed.any():
                fresh = model.seed(episodes, 32, 48, device)
                state = torch.where(missed[:, None, None, None], fresh, state)
        events = (game["hits"] + game["misses"]).sum().clamp_min(1.0)
        hr = float((game["hits"].sum() / events).cpu())
        out.append({"blink": L, "hit_rate": round(hr, 4)})
        print("blink", L, hr)
    return out


def load_log(path, keys):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line.startswith("{"):
                continue
            d = json.loads(line)
            rows.append({k: d[k] for k in keys if k in d})
    return rows


def main():
    device = pick_device("auto")
    data = {}

    pong = load_checkpoint(os.path.join(ROOT, "results", "pong.pt"), device)
    data["pong_steps"] = pong_steps_sweep(pong, device, [1, 2, 3, 4, 6])
    data["pong_anticipation"] = pong_anticipation(pong, device)

    hard_path = os.path.join(ROOT, "results", "pong_hard.pt")
    if os.path.exists(hard_path):
        import train_pong as tp2
        tp2.VY_MAX = 0.065  # evaluate the hard model on its own ball distribution
        hard = load_checkpoint(hard_path, device)
        data["pong_hard_steps"] = pong_steps_sweep(hard, device, [1, 2, 3, 4, 6])
        data["pong_hard_anticipation"] = pong_anticipation(hard, device)
        data["pong_hard_blink"] = pong_blink(hard, device)
        tp2.VY_MAX = 0.035
    data["pong_blink"] = pong_blink(pong, device)

    maze = load_checkpoint(os.path.join(ROOT, "results", "maze.pt"), device)
    data["maze_sweep"] = maze_sweep(maze, device, sizes_m=[16, 24, 32],
                                    steps_list=[16, 32, 48, 64, 96, 128, 192, 256])
    data["maze_wavefront"] = maze_wavefront(maze, device)

    data["train_curves"] = {
        "catch": load_log(os.path.join(ROOT, "results", "catch_log.jsonl"), ["step", "hit_rate"]),
        "pong": load_log(os.path.join(ROOT, "results", "pong_log.jsonl"), ["step", "hit_rate"]),
        "maze": load_log(os.path.join(ROOT, "results", "maze_log.jsonl"), ["step", "solve_rate"]),
    }

    out = os.path.join(ROOT, "web", "data.js")
    with open(out, "w") as f:
        f.write("window.NCA_DATA = ")
        json.dump(data, f)
        f.write(";\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
