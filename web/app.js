// Page bootstrap: demos, figures, dynamic stats, architecture diagram.
"use strict";

document.addEventListener("DOMContentLoaded", () => {
  const W = window.NCA_WEIGHTS || {};
  if (W.catch) initCatchDemo(W.catch);
  if (W.pong) initPongDemo(W.pong, W.pong_hard);
  if (W.maze) initMazeDemo(W.maze);
  drawArchDiagram(document.getElementById("arch-diagram"));
  const D = window.NCA_DATA;
  if (D) buildFigures(D);
});

const C_ORANGE = "#d96b1f", C_BLUE = "#3a7fc1", C_GREEN = "#3f9e5f",
      C_GRAY = "#8a8f99", C_PURPLE = "#8a5fbf", C_DARK = "#30343f";

function buildFigures(D) {
  // --- pong: hit rate vs steps/tick ---
  if (D.pong_steps) {
    const series = [{
      x: D.pong_steps.map(d => d.nca_steps),
      y: D.pong_steps.map(d => d.hit_rate),
      color: C_GRAY, label: "standard ball",
    }];
    if (D.pong_hard_steps) series.push({
      x: D.pong_hard_steps.map(d => d.nca_steps),
      y: D.pong_hard_steps.map(d => d.hit_rate),
      color: C_ORANGE, label: "fast ball",
    });
    lineChart(document.getElementById("fig-pong-steps"), {
      series,
      xlabel: "NCA updates per game tick", ylabel: "hit rate",
      title: "Pong skill vs. thinking budget",
      ymin: 0, ymax: 1, xticks: D.pong_steps.map(d => d.nca_steps),
    });
    const at = n => D.pong_steps.find(d => d.nca_steps === n).hit_rate;
    let txt =
      `Numbers behind the figure: at its training budget of 3 updates per tick the standard model returns ` +
      `${pct(at(3))} of balls; starved to a single update per tick it manages only ${pct(at(1))}, ` +
      `because a signal that can travel at most one cell per step cannot beat a ball crossing the 48-cell board in ~45 ticks ` +
      `once you account for the round trip from sighting to readout. Extra thinking time beyond training (6 steps/tick: ${pct(at(6))}) ` +
      `is absorbed gracefully — the dynamics it learned are stable, not tuned to a metronome.`;
    if (D.pong_hard_steps) {
      const ah = n => D.pong_hard_steps.find(d => d.nca_steps === n).hit_rate;
      txt += ` The fast-ball variant, playing its much harder game, keeps converting extra bandwidth into skill well past ` +
        `its training budget: ${pct(ah(3))} at 3 steps/tick, ${pct(ah(6))} at 6.`;
    }
    setText("pong-steps-text", txt);
  }
  // --- pong: anticipation (prediction advantage, both models if present) ---
  if (D.pong_anticipation) {
    const A = D.pong_anticipation;
    const adv = a => a.err_ball.map((e, i) => e - a.err_intercept[i]);
    const series = [{ x: A.t_center, y: adv(A), color: C_GRAY, label: "standard ball" }];
    if (D.pong_hard_anticipation) {
      const Ah = D.pong_hard_anticipation;
      series.push({ x: Ah.t_center, y: adv(Ah), color: C_ORANGE, label: "fast ball" });
    }
    series.push({ x: A.t_center, y: A.t_center.map(() => 0), color: "#c9c5bb", dash: "3 4", noMarkers: true });
    lineChart(document.getElementById("fig-pong-antic"), {
      series, xlabel: "game ticks until ball reaches paddle plane",
      ylabel: "prediction advantage", title: "Tracking or predicting?",
    });
  }
  // --- pong: blindfold/blink test ---
  if (D.pong_blink) {
    const series = [{
      x: D.pong_blink.map(d => d.blink), y: D.pong_blink.map(d => d.hit_rate),
      color: C_GRAY, label: "standard ball",
    }];
    if (D.pong_hard_blink) series.push({
      x: D.pong_hard_blink.map(d => d.blink), y: D.pong_hard_blink.map(d => d.hit_rate),
      color: C_ORANGE, label: "fast ball",
    });
    lineChart(document.getElementById("fig-pong-blink"), {
      series, xlabel: "blindfold length (game ticks)", ylabel: "hit rate",
      title: "Playing from memory", ymin: 0, ymax: 1,
    });
  }
  // --- maze: solve rate vs steps per size ---
  if (D.maze_sweep) {
    const sizes = [...new Set(D.maze_sweep.map(d => d.size))];
    const colors = [C_BLUE, C_ORANGE, C_PURPLE];
    lineChart(document.getElementById("fig-maze-steps"), {
      series: sizes.map((s, i) => ({
        x: D.maze_sweep.filter(d => d.size === s).map(d => d.nca_steps),
        y: D.maze_sweep.filter(d => d.size === s).map(d => d.solve_rate),
        color: colors[i], label: `${s}×${s}`,
      })),
      xlabel: "NCA step budget", ylabel: "solve rate",
      title: "Solve rate vs. step budget & board size",
      ymin: 0, ymax: 1,
    });
    const best = sz => Math.max(...D.maze_sweep.filter(d => d.size === sz).map(d => d.solve_rate));
    const at = (sz, st) => (D.maze_sweep.find(d => d.size === sz && d.nca_steps === st) || {}).solve_rate;
    setText("maze-steps-text",
      `Two things to notice. First, solve rate climbs with step budget and then stays flat — the persistence training holds. ` +
      `On its training size (33×33) the model peaks at ${pct(best(33))}. Second, on 49×49 and 65×65 boards it has never seen, ` +
      `it reaches ${pct(best(49))} and ${pct(best(65))}: the local rule scales to bigger worlds, but bigger boards need ` +
      `proportionally more steps (at a 32-step budget the 65×65 board sits at just ${pct(at(65, 32))} — the wavefront simply ` +
      `hasn't arrived yet), and the field's trained dynamic range (zero at distance 120) starts to truncate the longest corridors.`);
  }
  // --- maze wavefront (gradient correctness by distance & time) ---
  if (D.maze_wavefront) {
    const Wf = D.maze_wavefront;
    const times = Object.keys(Wf.curves).map(Number).sort((a, b) => a - b);
    const palette = ["#c6dbef", "#85b5dd", "#4f8fc4", "#2c6aa0", "#1b4a78"];
    const series = times.map((t, i) => {
      const xs = [], ys = [];
      Wf.curves[String(t)].forEach((v, j) => { if (v !== null) { xs.push(Wf.dist_center[j]); ys.push(v); } });
      return { x: xs, y: ys, color: palette[i % palette.length], label: `${t} steps` };
    });
    const xs = Wf.dist_center;
    series.push({ x: [xs[0], xs[xs.length - 1]], y: [0.5, 0.5], color: "#c9c5bb", dash: "3 4", noMarkers: true });
    lineChart(document.getElementById("fig-maze-wavefront"), {
      series, xlabel: "true shortest-path distance from goal (cells)",
      ylabel: "cells pointing the right way", title: "The correctness wavefront",
      ymin: 0.3, ymax: 1, markers: false,
    });
  }
  // --- training curves ---
  if (D.train_curves) {
    const tc = D.train_curves;
    const mk = (id, rows, key, color, ylab) => lineChart(document.getElementById(id), {
      series: [{ x: rows.map(r => r.step), y: rows.map(r => r[key]), color }],
      xlabel: "optimizer step", ylabel: ylab, ymin: 0, ymax: 1, markers: false,
      width: 380, height: 240,
    });
    mk("fig-train-catch", tc.catch, "hit_rate", C_GREEN, "hit rate");
    mk("fig-train-pong", tc.pong, "hit_rate", C_BLUE, "hit rate");
    mk("fig-train-maze", tc.maze, "solve_rate", C_ORANGE, "solve rate");
    const last = tc.catch[tc.catch.length - 1];
    setText("stat-catch", `a ${pct(last.hit_rate)} catch rate`);
  }
}

function setText(id, text) {
  const e = document.getElementById(id);
  if (e) e.textContent = text;
}

function pct(v) { return Math.round(v * 100) + "%"; }

// ---------- architecture diagram (hand-rolled SVG) ----------

function drawArchDiagram(el) {
  if (!el) return;
  const ns = "http://www.w3.org/2000/svg";
  el.innerHTML = `
<svg viewBox="0 0 760 240" xmlns="${ns}" font-family="Helvetica Neue, Arial, sans-serif">
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
      <path d="M0 0 L10 5 L0 10 z" fill="#6b7280"/>
    </marker>
  </defs>
  <!-- grid of cells -->
  <g>
    ${(() => {
      let s = "";
      for (let y = 0; y < 5; y++)
        for (let x = 0; x < 5; x++) {
          const cx = 30 + x * 22, cy = 60 + y * 22;
          const center = x === 2 && y === 2;
          const nbr = Math.abs(x - 2) <= 1 && Math.abs(y - 2) <= 1;
          s += `<rect x="${cx}" y="${cy}" width="19" height="19" rx="3" fill="${center ? "#d96b1f" : nbr ? "#f3c89e" : "#e8e4da"}"/>`;
        }
      return s;
    })()}
    <text x="84" y="44" text-anchor="middle" font-size="12" fill="#374151">one cell + its 3×3 hood</text>
    <text x="84" y="196" text-anchor="middle" font-size="11" fill="#6b7280">16 state ch + obs ch</text>
  </g>
  <path d="M 152 115 H 188" stroke="#6b7280" stroke-width="1.5" marker-end="url(#arr)"/>
  <!-- perception -->
  <g>
    <rect x="192" y="72" width="118" height="86" rx="8" fill="#fff" stroke="#d96b1f" stroke-width="1.5"/>
    <text x="251" y="95" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1f2430">4 fixed filters</text>
    <text x="251" y="113" text-anchor="middle" font-size="11" fill="#6b7280">identity · sobel x</text>
    <text x="251" y="128" text-anchor="middle" font-size="11" fill="#6b7280">sobel y · laplacian</text>
    <text x="251" y="148" text-anchor="middle" font-size="11" fill="#374151">→ 76 features</text>
  </g>
  <path d="M 314 115 H 350" stroke="#6b7280" stroke-width="1.5" marker-end="url(#arr)"/>
  <!-- mlp -->
  <g>
    <rect x="354" y="72" width="128" height="86" rx="8" fill="#fff" stroke="#3a7fc1" stroke-width="1.5"/>
    <text x="418" y="95" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1f2430">shared 1×1 MLP</text>
    <text x="418" y="115" text-anchor="middle" font-size="11" fill="#6b7280">76 → 96 → 16</text>
    <text x="418" y="131" text-anchor="middle" font-size="11" fill="#6b7280">ReLU, last layer</text>
    <text x="418" y="146" text-anchor="middle" font-size="11" fill="#6b7280">init to zero</text>
  </g>
  <path d="M 486 115 H 522" stroke="#6b7280" stroke-width="1.5" marker-end="url(#arr)"/>
  <!-- update -->
  <g>
    <rect x="526" y="72" width="130" height="86" rx="8" fill="#fff" stroke="#3f9e5f" stroke-width="1.5"/>
    <text x="591" y="95" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1f2430">gentle update</text>
    <text x="591" y="115" text-anchor="middle" font-size="11" fill="#6b7280">state += tanh(Δ)·0.1</text>
    <text x="591" y="131" text-anchor="middle" font-size="11" fill="#6b7280">each cell fires with</text>
    <text x="591" y="146" text-anchor="middle" font-size="11" fill="#6b7280">prob 0.5 (games)</text>
  </g>
  <path d="M 656 115 C 700 115 700 210 380 210 C 120 210 90 210 88 174" stroke="#9a958a" stroke-width="1.3" fill="none" stroke-dasharray="4 4" marker-end="url(#arr)"/>
  <text x="380" y="228" text-anchor="middle" font-size="11.5" fill="#6b7280">repeat every step, same weights at every cell — 8,928 parameters total</text>
</svg>`;
}
