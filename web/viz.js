// Canvas renderers: game views, hidden-channel mosaics, readout overlays,
// and a tiny dependency-free SVG line chart for the figures.
"use strict";

// diverging colormap for hidden state (blue - white - orange)
function divergeColor(v) {
  const t = Math.max(-1, Math.min(1, v));
  if (t < 0) {
    const s = -t;
    return [Math.round(255 - 205 * s), Math.round(255 - 130 * s), 255];
  }
  const s = t;
  return [255, Math.round(255 - 120 * s), Math.round(255 - 215 * s)];
}

// sequential colormap for value fields (deep indigo -> warm yellow), v in [0,1]
function fieldColor(v) {
  const t = Math.max(0, Math.min(1, v));
  const r = Math.round(20 + 235 * Math.pow(t, 0.9));
  const g = Math.round(12 + 200 * Math.pow(t, 1.3));
  const b = Math.round(60 + 120 * Math.pow(t, 3) - 40 * t);
  return [r, g, Math.max(0, Math.min(255, b))];
}

class PixelCanvas {
  constructor(canvas, gridH, gridW, scale) {
    this.canvas = canvas;
    this.H = gridH; this.W = gridW;
    canvas.width = gridW * scale;
    canvas.height = gridH * scale;
    this.scale = scale;
    this.ctx = canvas.getContext("2d");
    this.off = document.createElement("canvas");
    this.off.width = gridW; this.off.height = gridH;
    this.octx = this.off.getContext("2d");
    this.img = this.octx.createImageData(gridW, gridH);
    this.ctx.imageSmoothingEnabled = false;
  }
  blit() {
    this.octx.putImageData(this.img, 0, 0);
    this.ctx.imageSmoothingEnabled = false;
    this.ctx.drawImage(this.off, 0, 0, this.canvas.width, this.canvas.height);
  }
  setPixel(i, r, g, b) {
    const d = this.img.data, o = i * 4;
    d[o] = r; d[o + 1] = g; d[o + 2] = b; d[o + 3] = 255;
  }
}

// Render 3 obs channels as RGB-ish composite with custom colors per channel.
// colors: array of [r,g,b] per obs channel; background dark.
function drawObsComposite(px, nca, colors, bg = [16, 18, 26]) {
  const N = px.H * px.W;
  for (let i = 0; i < N; i++) {
    let r = bg[0], g = bg[1], b = bg[2];
    for (let c = 0; c < colors.length; c++) {
      const v = Math.max(0, Math.min(1, nca.obs[c * N + i]));
      r += v * colors[c][0]; g += v * colors[c][1]; b += v * colors[c][2];
    }
    px.setPixel(i, Math.min(255, r), Math.min(255, g), Math.min(255, b));
  }
  px.blit();
}

// Mosaic of all state channels, in a wrap of `cols` columns.
class ChannelMosaic {
  constructor(container, nca, scale, onSelect) {
    this.nca = nca;
    this.tiles = [];
    container.innerHTML = "";
    for (let c = 0; c < nca.C; c++) {
      const wrap = document.createElement("div");
      wrap.className = "mosaic-tile";
      const cv = document.createElement("canvas");
      const label = document.createElement("span");
      label.textContent = c === nca.cfg.action_channel ? `ch ${c} ★` : `ch ${c}`;
      wrap.appendChild(cv); wrap.appendChild(label);
      container.appendChild(wrap);
      const px = new PixelCanvas(cv, nca.H, nca.W, scale);
      this.tiles.push(px);
      if (onSelect) {
        wrap.style.cursor = "pointer";
        wrap.addEventListener("click", () => onSelect(c));
      }
    }
  }
  draw(gain = 1.0) {
    const { nca } = this;
    const N = nca.H * nca.W;
    for (let c = 0; c < nca.C; c++) {
      const px = this.tiles[c];
      const off = c * N;
      for (let i = 0; i < N; i++) {
        const [r, g, b] = divergeColor(nca.state[off + i] * gain);
        px.setPixel(i, r, g, b);
      }
      px.blit();
    }
  }
}

// Single enlarged channel view with diverging colors
function drawChannel(px, nca, channel, gain = 1.0) {
  const N = px.H * px.W;
  const off = channel * N;
  for (let i = 0; i < N; i++) {
    const [r, g, b] = divergeColor(nca.state[off + i] * gain);
    px.setPixel(i, r, g, b);
  }
  px.blit();
}

// ---------- tiny SVG line charts ----------

function lineChart(el, opts) {
  // opts: {series: [{x:[],y:[],color,label,dash}], xlabel, ylabel, title, ymin, ymax, width, height, markers}
  const W = opts.width || 460, H = opts.height || 300;
  const m = { l: 52, r: 14, t: opts.title ? 30 : 14, b: 44 };
  const xs = opts.series.flatMap(s => s.x), ys = opts.series.flatMap(s => s.y);
  const xmin = opts.xmin !== undefined ? opts.xmin : Math.min(...xs);
  const xmax = opts.xmax !== undefined ? opts.xmax : Math.max(...xs);
  let ymin = opts.ymin !== undefined ? opts.ymin : Math.min(...ys);
  let ymax = opts.ymax !== undefined ? opts.ymax : Math.max(...ys);
  if (ymin === ymax) { ymin -= 1; ymax += 1; }
  const sx = v => m.l + (v - xmin) / (xmax - xmin) * (W - m.l - m.r);
  const sy = v => H - m.b - (v - ymin) / (ymax - ymin) * (H - m.t - m.b);
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.classList.add("chart");
  const mk = (tag, attrs, text) => {
    const e = document.createElementNS(ns, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.textContent = text;
    svg.appendChild(e);
    return e;
  };
  // gridlines + ticks
  const yticks = niceTicks(ymin, ymax, 5);
  for (const t of yticks) {
    if (t < ymin || t > ymax) continue;
    mk("line", { x1: m.l, x2: W - m.r, y1: sy(t), y2: sy(t), class: "gridline" });
    mk("text", { x: m.l - 8, y: sy(t) + 4, "text-anchor": "end", class: "ticklabel" }, fmtTick(t));
  }
  const xticks = opts.xticks || niceTicks(xmin, xmax, 6);
  for (const t of xticks) {
    if (t < xmin || t > xmax) continue;
    mk("line", { x1: sx(t), x2: sx(t), y1: H - m.b, y2: H - m.b + 4, class: "axis" });
    mk("text", { x: sx(t), y: H - m.b + 18, "text-anchor": "middle", class: "ticklabel" }, fmtTick(t));
  }
  mk("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: "axis" });
  mk("line", { x1: m.l, x2: m.l, y1: m.t, y2: H - m.b, class: "axis" });
  if (opts.xlabel) mk("text", { x: (m.l + W - m.r) / 2, y: H - 8, "text-anchor": "middle", class: "axislabel" }, opts.xlabel);
  if (opts.ylabel) {
    const e = mk("text", { x: 14, y: (m.t + H - m.b) / 2, "text-anchor": "middle", class: "axislabel" }, opts.ylabel);
    e.setAttribute("transform", `rotate(-90 14 ${(m.t + H - m.b) / 2})`);
  }
  if (opts.title) mk("text", { x: (m.l + W - m.r) / 2, y: 18, "text-anchor": "middle", class: "charttitle" }, opts.title);
  // series
  opts.series.forEach((s, si) => {
    let d = "";
    for (let i = 0; i < s.x.length; i++) d += (i ? "L" : "M") + sx(s.x[i]).toFixed(1) + " " + sy(s.y[i]).toFixed(1);
    const p = mk("path", { d, fill: "none", stroke: s.color, "stroke-width": 2.2 });
    if (s.dash) p.setAttribute("stroke-dasharray", s.dash);
    if (opts.markers !== false && !s.noMarkers)
      for (let i = 0; i < s.x.length; i++)
        mk("circle", { cx: sx(s.x[i]), cy: sy(s.y[i]), r: 3, fill: s.color });
    if (s.label) {
      const ly = m.t + 16 + si * 17;
      mk("line", { x1: W - m.r - 110, x2: W - m.r - 88, y1: ly - 4, y2: ly - 4, stroke: s.color, "stroke-width": 2.5, "stroke-dasharray": s.dash || "none" });
      mk("text", { x: W - m.r - 82, y: ly, class: "legendlabel" }, s.label);
    }
  });
  el.innerHTML = "";
  el.appendChild(svg);
}

function niceTicks(lo, hi, n) {
  const span = hi - lo;
  const step = Math.pow(10, Math.floor(Math.log10(span / n)));
  const err = span / n / step;
  const s = err >= 7.5 ? step * 10 : err >= 3.5 ? step * 5 : err >= 1.5 ? step * 2 : step;
  const ticks = [];
  for (let v = Math.ceil(lo / s) * s; v <= hi + 1e-9; v += s) ticks.push(Math.round(v * 1e9) / 1e9);
  return ticks;
}

function fmtTick(v) {
  if (Math.abs(v) >= 1000) return (v / 1000) + "k";
  return String(Math.round(v * 1000) / 1000);
}

if (typeof module !== "undefined")
  module.exports = { divergeColor, fieldColor, lineChart, niceTicks };
