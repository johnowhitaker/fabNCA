// Minimal NCA runtime: fixed 3x3 perception filters (identity, sobel-x, sobel-y,
// laplacian) + two 1x1 conv layers, matching train/nca_common.py with
// replicate ("clamp to edge") padding.
//
// Layout: channel-major Float32Array, i.e. value(c, y, x) = buf[(c*H + y)*W + x].

"use strict";

class NCA {
  constructor(weights, height, width) {
    this.cfg = weights.config;
    this.H = height;
    this.W = width;
    const C = this.cfg.state_channels;
    const O = this.cfg.obs_channels;
    const HID = this.cfg.hidden_channels;
    const P = (C + O) * 4;
    this.C = C; this.O = O; this.HID = HID; this.P = P;
    // flatten weights
    this.w1 = new Float32Array(HID * P);
    for (let i = 0; i < HID; i++)
      for (let j = 0; j < P; j++) this.w1[i * P + j] = weights.w1_weight[i][j];
    this.b1 = Float32Array.from(weights.w1_bias);
    this.w2 = new Float32Array(C * HID);
    for (let i = 0; i < C; i++)
      for (let j = 0; j < HID; j++) this.w2[i * HID + j] = weights.w2_weight[i][j];
    const N = height * width;
    this.state = new Float32Array(C * N);
    this.obs = new Float32Array(O * N);
    this.perceived = new Float32Array(P * N);
    this.hidden = new Float32Array(HID * N);
    this.rng = mulberry32(1234);
    this.reset();
  }

  reset() {
    const { C, H, W } = this;
    const N = H * W;
    this.state.fill(0);
    for (let i = 0; i < N; i++) this.state[i] = 1.0; // channel 0 = 1
    const noise = this.cfg.seed_noise;
    for (let c = 1; c < C; c++)
      for (let i = 0; i < N; i++)
        this.state[c * N + i] = noise * gauss(this.rng);
  }

  // perceive one plane (input: src offset into a buffer) into this.perceived at
  // 4 consecutive plane slots starting at outPlane.
  _perceivePlane(buf, srcPlane, outPlane) {
    const { H, W } = this;
    const N = H * W;
    const src = srcPlane * N;
    const oId = (outPlane) * N, oSx = (outPlane + 1) * N, oSy = (outPlane + 2) * N, oLap = (outPlane + 3) * N;
    const p = this.perceived;
    for (let y = 0; y < H; y++) {
      const ym = y > 0 ? y - 1 : 0;
      const yp = y < H - 1 ? y + 1 : H - 1;
      const r0 = src + ym * W, r1 = src + y * W, r2 = src + yp * W;
      const out = y * W;
      for (let x = 0; x < W; x++) {
        const xm = x > 0 ? x - 1 : 0;
        const xp = x < W - 1 ? x + 1 : W - 1;
        const a = buf[r0 + xm], b = buf[r0 + x], c = buf[r0 + xp];
        const d = buf[r1 + xm], e = buf[r1 + x], f = buf[r1 + xp];
        const g = buf[r2 + xm], h = buf[r2 + x], i = buf[r2 + xp];
        p[oId + out + x] = e;
        p[oSx + out + x] = (-a + c - 2 * d + 2 * f - g + i) / 8.0;
        p[oSy + out + x] = (-a - 2 * b - c + g + 2 * h + i) / 8.0;
        p[oLap + out + x] = (a + 2 * b + c + 2 * d - 12 * e + 2 * f + g + 2 * h + i) / 16.0;
      }
    }
  }

  step() {
    const { C, O, HID, P, H, W } = this;
    const N = H * W;
    for (let c = 0; c < C; c++) this._perceivePlane(this.state, c, c * 4);
    for (let o = 0; o < O; o++) this._perceivePlane(this.obs, o, (C + o) * 4);
    const per = this.perceived, hid = this.hidden, w1 = this.w1, b1 = this.b1, w2 = this.w2;
    // hidden = relu(w1 @ perceived + b1)
    for (let i = 0; i < HID; i++) {
      const hOff = i * N, wOff = i * P;
      hid.fill(0, hOff, hOff + N);
      for (let j = 0; j < P; j++) {
        const w = w1[wOff + j];
        if (w === 0) continue;
        const pOff = j * N;
        for (let n = 0; n < N; n++) hid[hOff + n] += w * per[pOff + n];
      }
      const bias = b1[i];
      for (let n = 0; n < N; n++) {
        const v = hid[hOff + n] + bias;
        hid[hOff + n] = v > 0 ? v : 0;
      }
    }
    // delta = tanh(w2 @ hidden) * delta_scale; state += delta * (rand < update_rate)
    const ds = this.cfg.delta_scale;
    const ur = this.cfg.update_rate;
    const st = this.state;
    const mask = ur < 1.0 ? this._updateMask() : null;
    for (let c = 0; c < C; c++) {
      const sOff = c * N, wOff = c * HID;
      const acc = this._acc || (this._acc = new Float32Array(N));
      acc.fill(0);
      for (let j = 0; j < HID; j++) {
        const w = w2[wOff + j];
        if (w === 0) continue;
        const hOff = j * N;
        for (let n = 0; n < N; n++) acc[n] += w * hid[hOff + n];
      }
      if (mask) {
        for (let n = 0; n < N; n++) st[sOff + n] += Math.tanh(acc[n]) * ds * mask[n];
      } else {
        for (let n = 0; n < N; n++) st[sOff + n] += Math.tanh(acc[n]) * ds;
      }
    }
  }

  _updateMask() {
    const N = this.H * this.W;
    const m = this._mask || (this._mask = new Float32Array(N));
    const ur = this.cfg.update_rate, rng = this.rng;
    for (let n = 0; n < N; n++) m[n] = rng() < ur ? 1 : 0;
    return m;
  }

  run(steps) { for (let s = 0; s < steps; s++) this.step(); }
}

function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gauss(rng) {
  // Box-Muller
  let u = 0, v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

if (typeof module !== "undefined") module.exports = { NCA, mulberry32, gauss };
