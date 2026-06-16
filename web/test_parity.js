// Node parity test: JS NCA runtime vs PyTorch fixture.
// Usage: node test_parity.js [catch pong maze]
"use strict";
const fs = require("fs");
const path = require("path");
const { NCA } = require("./nca.js");

const names = process.argv.length > 2 ? process.argv.slice(2) : ["catch", "pong", "pong_hard", "maze"];
let failed = false;

for (const name of names) {
  const wPath = path.join(__dirname, "weights", `${name}.json`);
  const fPath = path.join(__dirname, "weights", `${name}_fixture.json`);
  if (!fs.existsSync(wPath) || !fs.existsSync(fPath)) {
    console.log(`${name}: SKIP (missing files)`);
    continue;
  }
  const weights = JSON.parse(fs.readFileSync(wPath));
  const fix = JSON.parse(fs.readFileSync(fPath));
  weights.config.update_rate = 1.0; // deterministic for parity
  const nca = new NCA(weights, fix.height, fix.width);
  const N = fix.height * fix.width;
  // zero-noise seed: channel 0 = 1, rest 0
  nca.state.fill(0);
  for (let i = 0; i < N; i++) nca.state[i] = 1.0;
  nca.obs.set(fix.obs);
  nca.run(fix.steps);
  let maxErr = 0;
  for (let i = 0; i < fix.expected.length; i++) {
    const e = Math.abs(nca.state[i] - fix.expected[i]);
    if (e > maxErr) maxErr = e;
  }
  const ok = maxErr < 1e-4;
  if (!ok) failed = true;
  console.log(`${name}: max abs err ${maxErr.toExponential(2)} -> ${ok ? "PASS" : "FAIL"}`);
}
process.exit(failed ? 1 : 0);
