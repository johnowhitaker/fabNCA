// Interactive demo controllers wiring NCA + games + viz to the DOM.
"use strict";

// Run callback at ~tickHz only while `el` is visible on screen and not paused.
class DemoLoop {
  constructor(el, tickHz, fn) {
    this.fn = fn;
    this.period = 1000 / tickHz;
    this.visible = false;
    this.paused = false;
    this.last = 0;
    const io = new IntersectionObserver(es => {
      for (const e of es) this.visible = e.isIntersecting;
    }, { threshold: 0.05 });
    io.observe(el);
    const loop = (t) => {
      if (this.visible && !this.paused && t - this.last >= this.period * 0.7) {
        this.last = t;
        this.fn();
      }
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  }
}

function el(id) { return document.getElementById(id); }

function makeButton(parent, label, fn) {
  const b = document.createElement("button");
  b.textContent = label;
  b.addEventListener("click", fn);
  parent.appendChild(b);
  return b;
}

// readout strip: horizontal prob distribution + markers
function drawReadoutStrip(canvas, probs, coord, truth, horizontal = true) {
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#10131c";
  ctx.fillRect(0, 0, W, H);
  const n = probs.length;
  let mx = 0;
  for (const p of probs) mx = Math.max(mx, p);
  ctx.fillStyle = "#e8a33d";
  for (let i = 0; i < n; i++) {
    const h = (probs[i] / (mx + 1e-9)) * (H - 6);
    if (horizontal) ctx.fillRect((i / n) * W, H - h, W / n + 0.5, h);
    else ctx.fillRect(0, (i / n) * H, (probs[i] / (mx + 1e-9)) * (W - 6), H / n + 0.5);
  }
  const mark = (v, color) => {
    const t = (v + 1) / 2;
    ctx.fillStyle = color;
    if (horizontal) ctx.fillRect(t * W - 1.5, 0, 3, H);
    else ctx.fillRect(0, t * H - 1.5, W, 3);
  };
  if (truth !== undefined && truth !== null) mark(truth, "rgba(120,220,160,0.9)");
  mark(coord, "#5ab8ff");
}

// ============================== CATCH ==============================

function initCatchDemo(weights) {
  const H = 32, W = 48;
  const nca = new NCA(weights, H, W);
  const game = new CatchGame();
  const gamePx = new PixelCanvas(el("catch-game"), H, W, 9);
  const mosaic = new ChannelMosaic(el("catch-mosaic"), nca, 2);
  const strip = el("catch-readout");
  const score = el("catch-score");
  let dragging = false;

  const canvas = gamePx.canvas;
  const setTarget = (ev) => {
    const r = canvas.getBoundingClientRect();
    const nx = ((ev.clientX - r.left) / r.width) * 2 - 1;
    game.targetX = Math.max(-0.95, Math.min(0.95, nx));
  };
  canvas.addEventListener("pointerdown", e => { dragging = true; setTarget(e); canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointermove", e => { if (dragging) setTarget(e); });
  canvas.addEventListener("pointerup", () => dragging = false);

  const controls = el("catch-controls");
  const pauseBtn = makeButton(controls, "pause", () => {
    loop.paused = !loop.paused;
    pauseBtn.textContent = loop.paused ? "resume" : "pause";
  });
  makeButton(controls, "new drop", () => { game.reset(); nca.reset(); });

  const loop = new DemoLoop(canvas, 18, () => {
    game.render(nca);
    nca.run(3);
    const { coord, probs } = game.readout(nca, nca.cfg.action_channel);
    const ev = game.step(coord);
    if (ev.landed) nca.reset();
    drawObsComposite(gamePx, nca, [[255, 150, 40], [60, 200, 255], [90, 90, 110]]);
    // crisp paddle + target overlay
    const ctx = gamePx.ctx, s = gamePx.scale;
    const toX = v => (v + 1) / 2 * W * s, toY = v => (v + 1) / 2 * H * s;
    ctx.strokeStyle = "rgba(255,255,255,0.5)";
    ctx.beginPath(); ctx.arc(toX(game.targetX), toY(game.targetY), 5, 0, 7); ctx.stroke();
    mosaic.draw(1.4);
    drawReadoutStrip(strip, probs, coord, game.targetX);
    score.textContent = `caught ${game.hits} · dropped ${game.misses}`;
  });
}

// ============================== PONG ==============================

function initPongDemo(weights, hardWeights) {
  const H = 32, W = 48;
  let nca = new NCA(weights, H, W);
  const game = new PongGame();
  game.playerActive = true;
  const gamePx = new PixelCanvas(el("pong-game"), H, W, 11);
  const mosaic = new ChannelMosaic(el("pong-mosaic"), nca, 2);
  const strip = el("pong-readout");
  const score = el("pong-score");
  let mouseY = null;
  let ncaSteps = 3;
  let showIntercept = true;

  const canvas = gamePx.canvas;
  canvas.addEventListener("pointermove", e => {
    const r = canvas.getBoundingClientRect();
    mouseY = ((e.clientY - r.top) / r.height) * 2 - 1;
  });
  canvas.addEventListener("pointerleave", () => mouseY = null);

  const controls = el("pong-controls");
  const pauseBtn = makeButton(controls, "pause", () => {
    loop.paused = !loop.paused;
    pauseBtn.textContent = loop.paused ? "resume" : "pause";
  });
  makeButton(controls, "reset score", () => {
    game.hits = game.misses = game.playerHits = game.playerMisses = 0;
  });
  const blindBtn = makeButton(el("pong-controls2"), "blindfold (hold me)", () => {});
  for (const evn of ["pointerdown"]) blindBtn.addEventListener(evn, e => {
    game.blindfold = true; blindBtn.setPointerCapture(e.pointerId);
  });
  for (const evn of ["pointerup", "pointercancel", "pointerleave"])
    blindBtn.addEventListener(evn, () => game.blindfold = false);

  const stepsLabel = el("pong-steps-label");
  el("pong-steps").addEventListener("input", e => {
    ncaSteps = +e.target.value;
    stepsLabel.textContent = ncaSteps;
  });
  const speedLabel = el("pong-speed-label");
  el("pong-speed").addEventListener("input", e => {
    game.speedScale = +e.target.value / 100;
    speedLabel.textContent = game.speedScale.toFixed(1) + "×";
  });
  el("pong-show-icpt").addEventListener("change", e => showIntercept = e.target.checked);
  const hardToggle = el("pong-hard-model");
  if (hardToggle && hardWeights) hardToggle.addEventListener("change", e => {
    nca = new NCA(e.target.checked ? hardWeights : weights, H, W);
    mosaic.nca = nca;
    game.vyMax = e.target.checked ? 0.065 : 0.035;
    game.reset();
  });

  const loop = new DemoLoop(canvas, 20, () => {
    game.render(nca);
    nca.run(ncaSteps);
    const { coord, probs } = game.readout(nca, nca.cfg.action_channel);
    // autopilot for the player's paddle when mouse is away: lazy ball tracking
    const playerTarget = mouseY !== null ? mouseY : game.ballY * 0.9;
    const ev = game.step(coord, playerTarget);
    if (ev.ncaMiss || ev.playerMiss) nca.reset();

    drawObsComposite(gamePx, nca, [[255, 170, 40], [60, 200, 255], [70, 70, 95]]);
    const ctx = gamePx.ctx, s = gamePx.scale;
    const toX = v => (v + 1) / 2 * W * s, toY = v => (v + 1) / 2 * H * s;
    // while blindfolded the NCA can't see the ball — show the human a ghost
    if (game.blindfold) {
      ctx.strokeStyle = "rgba(255,200,120,0.9)";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.arc(toX(game.ballX), toY(game.ballY), 7, 0, 7);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    // player paddle (lives just inside the left wall)
    ctx.fillStyle = mouseY !== null ? "#7ce28a" : "rgba(124,226,138,0.55)";
    ctx.fillRect(toX(-0.99), toY(game.playerY - PONG.PADDLE_HALF), 5, (PONG.PADDLE_HALF * 2) / 2 * H * s);
    // analytic intercept ghost
    if (showIntercept) {
      const icpt = game.intercept();
      ctx.strokeStyle = "rgba(120,220,160,0.85)";
      ctx.lineWidth = 1.5;
      const ix = toX(PONG.PADDLE_X), iy = toY(icpt.y);
      ctx.beginPath();
      ctx.moveTo(ix - 6, iy); ctx.lineTo(ix + 6, iy);
      ctx.moveTo(ix, iy - 6); ctx.lineTo(ix, iy + 6);
      ctx.stroke();
    }
    // NCA readout marker
    ctx.fillStyle = "#5ab8ff";
    ctx.beginPath();
    const ay = toY(coord);
    ctx.moveTo(toX(1) - 2, ay); ctx.lineTo(toX(1) - 10, ay - 5); ctx.lineTo(toX(1) - 10, ay + 5);
    ctx.fill();
    mosaic.draw(1.4);
    drawReadoutStrip(strip, probs, coord, showIntercept ? game.intercept().y : null, false);
    score.textContent = `NCA saves ${game.hits} · NCA misses ${game.misses}  |  your saves ${game.playerHits} · your misses ${game.playerMisses}`;
  });
}

// ============================== MAZE ==============================

function initMazeDemo(weights) {
  const S = 33;
  const nca = new NCA(weights, S, S);
  const world = new MazeWorld(S);
  const scale = 13;
  const gamePx = new PixelCanvas(el("maze-game"), S, S, scale);
  const mosaic = new ChannelMosaic(el("maze-mosaic"), nca, 2);
  const stepEl = el("maze-stepcount");
  let tool = "wall";
  let stepsPerFrame = 2;
  let ncaStepCount = 0;
  let agents = [];   // {pos, trail, penalty}
  let agentTick = 0;

  const canvas = gamePx.canvas;
  const cellAt = (e) => {
    const r = canvas.getBoundingClientRect();
    const x = Math.floor(((e.clientX - r.left) / r.width) * S);
    const y = Math.floor(((e.clientY - r.top) / r.height) * S);
    return [Math.max(0, Math.min(S - 1, y)), Math.max(0, Math.min(S - 1, x))];
  };
  let drawing = false;
  const applyTool = (e) => {
    const [y, x] = cellAt(e);
    const i = y * S + x;
    if (tool === "wall") {
      if (y === world.goal[0] && x === world.goal[1]) return;
      world.walls[i] = 1;
    } else if (tool === "erase") {
      world.walls[i] = 0;
    } else if (tool === "goal") {
      if (world.walls[i] === 0) { world.goal = [y, x]; }
    } else if (tool === "agent") {
      if (world.walls[i] === 0) agents.push({ pos: [y, x], trail: [], penalty: new Float32Array(S * S) });
    } else if (tool === "zap") {
      // reset state to seed within a radius — watch it heal
      const rad = 5;
      const N = S * S;
      for (let yy = Math.max(0, y - rad); yy <= Math.min(S - 1, y + rad); yy++)
        for (let xx = Math.max(0, x - rad); xx <= Math.min(S - 1, x + rad); xx++) {
          if ((yy - y) ** 2 + (xx - x) ** 2 > rad * rad) continue;
          const j = yy * S + xx;
          for (let c = 0; c < nca.C; c++) nca.state[c * N + j] = c === 0 ? 1 : 0;
        }
    }
  };
  canvas.addEventListener("pointerdown", e => {
    drawing = true; applyTool(e); canvas.setPointerCapture(e.pointerId);
    if (tool === "agent" || tool === "zap") drawing = false;
  });
  canvas.addEventListener("pointermove", e => { if (drawing) applyTool(e); });
  canvas.addEventListener("pointerup", () => drawing = false);

  // tool radio buttons
  for (const r of document.querySelectorAll("input[name=maze-tool]"))
    r.addEventListener("change", e => tool = e.target.value);

  const controls = el("maze-controls");
  makeButton(controls, "new maze", () => {
    world.newMaze(); nca.reset(); ncaStepCount = 0; agents = [];
  });
  makeButton(controls, "open room", () => {
    world.clearWalls(); nca.reset(); ncaStepCount = 0; agents = [];
  });
  makeButton(controls, "reset field", () => { nca.reset(); ncaStepCount = 0; });
  makeButton(controls, "clear agents", () => agents = []);
  el("maze-speed").addEventListener("input", e => stepsPerFrame = +e.target.value);

  new DemoLoop(canvas, 30, () => {
    world.render(nca);
    if (stepsPerFrame > 0) {
      nca.run(stepsPerFrame);
      ncaStepCount += stepsPerFrame;
    }
    // agents move every other frame
    agentTick++;
    if (agentTick % 2 === 0) {
      for (const a of agents) {
        if (a.pos[0] === world.goal[0] && a.pos[1] === world.goal[1]) continue;
        a.trail.push([a.pos[0], a.pos[1]]);
        if (a.trail.length > 60) a.trail.shift();
        a.pos = world.agentStep(nca, nca.cfg.action_channel, a.pos, a.penalty);
      }
    }
    // draw: walls + value field + goal + agents
    const N = S * S;
    const ch = nca.cfg.action_channel * N;
    for (let i = 0; i < N; i++) {
      if (world.walls[i] === 1) { gamePx.setPixel(i, 36, 38, 52); continue; }
      const v = nca.state[ch + i];
      const [r, g, b] = fieldColor(v);
      gamePx.setPixel(i, r, g, b);
    }
    gamePx.blit();
    const ctx = gamePx.ctx;
    // trails + agents
    for (const a of agents) {
      ctx.fillStyle = "rgba(90,184,255,0.25)";
      for (const [ty, tx] of a.trail) ctx.fillRect(tx * scale + scale * 0.3, ty * scale + scale * 0.3, scale * 0.4, scale * 0.4);
      ctx.fillStyle = "#ffffff";
      ctx.beginPath();
      ctx.arc(a.pos[1] * scale + scale / 2, a.pos[0] * scale + scale / 2, scale * 0.32, 0, 7);
      ctx.fill();
      ctx.strokeStyle = "#3578b8"; ctx.stroke();
    }
    // goal
    ctx.fillStyle = "#7ce28a";
    ctx.beginPath();
    ctx.arc(world.goal[1] * scale + scale / 2, world.goal[0] * scale + scale / 2, scale * 0.38, 0, 7);
    ctx.fill();
    ctx.strokeStyle = "#1b5e33"; ctx.lineWidth = 1.5; ctx.stroke();
    mosaic.draw(1.4);
    stepEl.textContent = `${ncaStepCount} NCA steps`;
  });
}
