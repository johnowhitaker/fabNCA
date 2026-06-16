// JS ports of the training environments (train/train_catch.py, train_pong.py,
// train_maze.py). Coordinates are normalized: x,y in [-1, 1].
"use strict";

// ---------- shared readout helpers ----------

// soft-argmax over an array of logits with the training temperature scheme
function softArgmax(logits, temperature) {
  let mx = -Infinity;
  for (const v of logits) if (v > mx) mx = v;
  const n = logits.length;
  let sum = 0;
  const p = new Float64Array(n);
  for (let i = 0; i < n; i++) { p[i] = Math.exp((logits[i] - mx) / temperature); sum += p[i]; }
  let coord = 0;
  for (let i = 0; i < n; i++) {
    p[i] /= sum;
    coord += p[i] * (-1 + (2 * i) / (n - 1));
  }
  return { coord, probs: p };
}

// logsumexp pooling of a rectangular region of one state channel, along `axis`.
// Returns logits over the other axis. Matches: logsumexp(region/0.25)*0.25
function poolRegion(nca, channel, y0, y1, x0, x1, axis) {
  const { H, W } = nca;
  const N = H * W;
  const base = channel * N;
  const outLen = axis === "x" ? (y1 - y0) : (x1 - x0);
  const logits = new Float64Array(outLen);
  for (let o = 0; o < outLen; o++) {
    let m = -Infinity;
    const ys = axis === "x" ? [y0 + o, y0 + o + 1] : [y0, y1];
    const xs = axis === "x" ? [x0, x1] : [x0 + o, x0 + o + 1];
    for (let y = ys[0]; y < ys[1]; y++)
      for (let x = xs[0]; x < xs[1]; x++)
        m = Math.max(m, nca.state[base + y * W + x] / 0.25);
    let s = 0;
    for (let y = ys[0]; y < ys[1]; y++)
      for (let x = xs[0]; x < xs[1]; x++)
        s += Math.exp(nca.state[base + y * W + x] / 0.25 - m);
    logits[o] = (m + Math.log(s)) * 0.25;
  }
  return logits;
}

// ---------- Catch ----------

class CatchGame {
  constructor(rng) {
    this.rng = rng || Math.random;
    this.hits = 0; this.misses = 0;
    this.reset();
  }
  reset() {
    const r = this.rng;
    this.targetX = r() * 1.7 - 0.85;
    this.targetY = r() * 0.35 - 1.0;
    this.speed = r() * 0.025 + 0.030;
    this.paddleX = r() * 1.2 - 0.6;
  }
  step(actionX) {
    const move = Math.tanh((actionX - this.paddleX) / 0.18) * 0.060;
    this.paddleX = Math.min(0.82, Math.max(-0.82, this.paddleX + move));
    this.targetY += this.speed;
    if (this.targetY >= 0.88) {
      const hit = Math.abs(this.targetX - this.paddleX) <= 0.18 + 0.055;
      if (hit) this.hits++; else this.misses++;
      this.reset();
      return { landed: true, hit };
    }
    return { landed: false, hit: false };
  }
  // writes obs channels [target, paddle, floor] into nca.obs
  render(nca) {
    const { H, W } = nca;
    const N = H * W;
    const obs = nca.obs;
    for (let y = 0; y < H; y++) {
      const ny = -1 + (2 * y) / (H - 1);
      const py = Math.exp(-((ny - 0.88) ** 2) / (2 * 0.018 * 0.018));
      const fl = Math.exp(-Math.abs(ny - 0.98) / 0.025);
      for (let x = 0; x < W; x++) {
        const nx = -1 + (2 * x) / (W - 1);
        const i = y * W + x;
        const tgt = Math.exp(-(((nx - this.targetX) ** 2) + ((ny - this.targetY) ** 2)) / (2 * 0.055 * 0.055));
        const pxv = 1 / (1 + Math.exp(-(0.18 - Math.abs(nx - this.paddleX)) / 0.018));
        obs[i] = Math.min(1, tgt);
        obs[N + i] = Math.min(1, pxv * py);
        obs[2 * N + i] = Math.min(1, fl);
      }
    }
  }
  readout(nca, channel) {
    const { H, W } = nca;
    const y0 = Math.round(0.82 * H);
    const logits = poolRegion(nca, channel, y0, H, 0, W, "y");
    return softArgmax(logits, 0.16);
  }
}

// ---------- Pong ----------

const PONG = {
  XLIM: 0.95, YLIM: 0.95, PADDLE_X: 0.88, PADDLE_HALF: 0.18,
  BALL_TOL: 0.07, PADDLE_SPEED: 0.06,
};

class PongGame {
  constructor(rng) {
    this.rng = rng || Math.random;
    this.ncaScore = 0;   // NCA paddle hits... we track rally hits & misses
    this.hits = 0; this.misses = 0;
    this.playerHits = 0; this.playerMisses = 0;
    this.playerY = 0;          // left paddle (user); plane at x = -XLIM
    this.playerActive = false; // if false, left side is a plain wall (training setup)
    this.speedScale = 1.0;
    this.blindfold = false;    // hide the ball from the NCA's observations
    this.vyMax = 0.035;        // 0.065 for the fast-ball variant
    this.reset();
  }
  reset() {
    const r = this.rng;
    this.ballX = r() * 0.6 - 0.9;
    this.ballY = r() * 1.4 - 0.7;
    this.vx = (r() * 0.020 + 0.025);
    this.vy = (r() * 2 - 1) * this.vyMax;
    this.paddleY = r() * 1.2 - 0.6;
  }
  intercept() {
    // analytic intercept with the NCA paddle plane (matches training target)
    const { XLIM, YLIM, PADDLE_X } = PONG;
    const dist = this.vx > 0 ? PADDLE_X - this.ballX
      : (this.ballX + XLIM) + (PADDLE_X + XLIM);
    const t = dist / Math.max(Math.abs(this.vx), 1e-6);
    const yRaw = this.ballY + this.vy * t;
    const period = 4 * YLIM;
    let u = ((yRaw + YLIM) % period + period) % period;
    const y = u <= 2 * YLIM ? u - YLIM : 3 * YLIM - u;
    return { y, t };
  }
  step(actionY, playerTargetY) {
    const C = PONG;
    const sp = this.speedScale;
    const move = Math.tanh((actionY - this.paddleY) / 0.18) * C.PADDLE_SPEED * sp;
    this.paddleY = Math.min(0.82, Math.max(-0.82, this.paddleY + move));
    if (this.playerActive && playerTargetY !== undefined) {
      const pm = Math.max(-C.PADDLE_SPEED * sp, Math.min(C.PADDLE_SPEED * sp, playerTargetY - this.playerY));
      this.playerY = Math.min(0.82, Math.max(-0.82, this.playerY + pm));
    }
    this.ballX += this.vx * sp;
    this.ballY += this.vy * sp;
    const ev = { ncaHit: false, ncaMiss: false, playerHit: false, playerMiss: false };
    // top/bottom
    if (this.ballY > C.YLIM) { this.ballY = 2 * C.YLIM - this.ballY; this.vy = -this.vy; }
    else if (this.ballY < -C.YLIM) { this.ballY = -2 * C.YLIM - this.ballY; this.vy = -this.vy; }
    // left: wall (training) or player paddle
    if (this.ballX < -C.XLIM) {
      let returns = true;
      if (this.playerActive) {
        returns = Math.abs(this.ballY - this.playerY) <= C.PADDLE_HALF + C.BALL_TOL;
        if (returns) ev.playerHit = true; else { ev.playerMiss = true; this.playerMisses++; }
      }
      if (returns) {
        this.ballX = -2 * C.XLIM - this.ballX;
        this.vx = -this.vx;
        if (this.playerActive) {
          // a touch of "english" from the player's paddle
          this.vy += 0.018 * ((this.ballY - this.playerY) / C.PADDLE_HALF);
          const cap = this.vyMax + 0.008;
          this.vy = Math.max(-cap, Math.min(cap, this.vy));
          this.playerHits++;
        }
      } else {
        this.reset();
        return ev;
      }
    }
    // right: NCA paddle plane
    if (this.ballX >= C.PADDLE_X) {
      if (Math.abs(this.ballY - this.paddleY) <= C.PADDLE_HALF + C.BALL_TOL) {
        ev.ncaHit = true; this.hits++;
        this.ballX = 2 * C.PADDLE_X - this.ballX;
        this.vx = -this.vx;
      } else {
        ev.ncaMiss = true; this.misses++;
        this.reset();
      }
    }
    return ev;
  }
  render(nca) {
    const { H, W } = nca;
    const N = H * W;
    const obs = nca.obs;
    const C = PONG;
    for (let y = 0; y < H; y++) {
      const ny = -1 + (2 * y) / (H - 1);
      const pyv = 1 / (1 + Math.exp(-(C.PADDLE_HALF - Math.abs(ny - this.paddleY)) / 0.018));
      const wy = Math.exp(-Math.abs(ny + 1) / 0.02) + Math.exp(-Math.abs(ny - 1) / 0.02);
      for (let x = 0; x < W; x++) {
        const nx = -1 + (2 * x) / (W - 1);
        const i = y * W + x;
        const ball = this.blindfold ? 0 :
          Math.exp(-(((nx - this.ballX) ** 2) + ((ny - this.ballY) ** 2)) / (2 * 0.07 * 0.07));
        const pxv = Math.exp(-((nx - C.PADDLE_X) ** 2) / (2 * 0.02 * 0.02));
        const walls = wy + Math.exp(-Math.abs(nx + 1) / 0.02);
        obs[i] = Math.min(1, ball);
        obs[N + i] = Math.min(1, pxv * pyv);
        obs[2 * N + i] = Math.min(1, walls);
      }
    }
  }
  readout(nca, channel) {
    const { H, W } = nca;
    const x0 = Math.round(0.85 * W);
    const logits = poolRegion(nca, channel, 0, H, x0, W, "x");
    return softArgmax(logits, 0.16);
  }
}

// ---------- Maze ----------

function genMaze(m, rng, braidP = 0.12) {
  const size = 2 * m + 1;
  const walls = new Float32Array(size * size).fill(1);
  const visited = new Uint8Array(m * m);
  const r0 = Math.floor(rng() * m), c0 = Math.floor(rng() * m);
  const stack = [[r0, c0]];
  visited[r0 * m + c0] = 1;
  walls[(2 * r0 + 1) * size + (2 * c0 + 1)] = 0;
  const dirs = [[0, 1], [0, -1], [1, 0], [-1, 0]];
  while (stack.length) {
    const [r, c] = stack[stack.length - 1];
    const nbrs = [];
    for (const [dr, dc] of dirs) {
      const nr = r + dr, nc = c + dc;
      if (nr >= 0 && nr < m && nc >= 0 && nc < m && !visited[nr * m + nc]) nbrs.push([nr, nc, dr, dc]);
    }
    if (!nbrs.length) { stack.pop(); continue; }
    const [nr, nc, dr, dc] = nbrs[Math.floor(rng() * nbrs.length)];
    visited[nr * m + nc] = 1;
    walls[(2 * r + 1 + dr) * size + (2 * c + 1 + dc)] = 0;
    walls[(2 * nr + 1) * size + (2 * nc + 1)] = 0;
    stack.push([nr, nc]);
  }
  for (let y = 1; y < size - 1; y++)
    for (let x = 1; x < size - 1; x++) {
      const i = y * size + x;
      if (walls[i] === 1 && rng() < braidP) {
        if ((walls[i - size] === 0 && walls[i + size] === 0) ||
            (walls[i - 1] === 0 && walls[i + 1] === 0)) walls[i] = 0;
      }
    }
  return walls;
}

class MazeWorld {
  constructor(size, rng) {
    this.size = size;
    this.rng = rng || Math.random;
    this.walls = new Float32Array(size * size);
    this.goal = [1, 1];
    this.newMaze();
  }
  newMaze() {
    const m = (this.size - 1) / 2;
    this.walls = genMaze(m, this.rng);
    // put the goal in a random free cell
    const free = [];
    for (let i = 0; i < this.walls.length; i++) if (this.walls[i] === 0) free.push(i);
    const g = free[Math.floor(this.rng() * free.length)];
    this.goal = [Math.floor(g / this.size), g % this.size];
  }
  clearWalls() {
    const s = this.size;
    this.walls.fill(0);
    for (let i = 0; i < s; i++) {
      this.walls[i] = 1; this.walls[(s - 1) * s + i] = 1;
      this.walls[i * s] = 1; this.walls[i * s + s - 1] = 1;
    }
  }
  render(nca) {
    const N = this.size * this.size;
    nca.obs.set(this.walls, 0);
    nca.obs.fill(0, N, 2 * N);
    nca.obs[N + this.goal[0] * this.size + this.goal[1]] = 1.0;
  }
  // one greedy step for an agent at [y, x] following channel `ch` uphill
  agentStep(nca, ch, pos, penalty) {
    const s = this.size, N = s * s;
    const base = ch * N;
    let best = -1e9, by = pos[0], bx = pos[1];
    for (const [dy, dx] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      const ny = pos[0] + dy, nx = pos[1] + dx;
      if (ny < 0 || ny >= s || nx < 0 || nx >= s) continue;
      if (this.walls[ny * s + nx] === 1) continue;
      const v = nca.state[base + ny * s + nx] - (penalty ? penalty[ny * s + nx] : 0);
      if (v > best) { best = v; by = ny; bx = nx; }
    }
    if (penalty) penalty[pos[0] * s + pos[1]] += 0.05;
    return [by, bx];
  }
}

if (typeof module !== "undefined") {
  module.exports = { CatchGame, PongGame, MazeWorld, genMaze, softArgmax, poolRegion, PONG };
}
