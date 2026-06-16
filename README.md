# fabNCA — What Can Neural Cellular Automata Do, Really?

Game-playing and puzzle-solving neural cellular automata, trained in PyTorch and
running live in the browser, with an interactive distill-style write-up.

## 📄 Read the research report

**→ [johnowhitaker.github.io/fabNCA](https://johnowhitaker.github.io/fabNCA/)**

The interactive article is the primary write-up of this project: every NCA runs
live in your browser (play Pong against a ~9k-param model, draw mazes and watch
the value field heal, throttle the grid's "speed of thought"). Findings and
evidence are summarized below.

Based on the recipe in `training_nca.md`
([gist](https://gist.github.com/johnowhitaker/bf664eb56dfe50b05d5ef319a0364dae)).

## Running the article locally

Open `web/index.html` (works from `file://`, or serve with
`python3 -m http.server -d web`). Everything on the page runs locally:

- **Catch** — the gist's worked example; drag the falling ball mid-drop.
- **Pong** — play the left paddle against the NCA; throttle its thinking with a
  slider, watch its readout vs. the true intercept.
- **Maze lab** — draw walls, move the goal, drop gradient-climbing agents, zap
  the field and watch it heal.
- Figures: thinking-budget ablations, tracking-vs-anticipation analysis,
  maze size generalization, value-field wavefront, training curves.

## Layout

```
train/            PyTorch training + analysis (run from inside train/)
  nca_common.py     shared model (16 state ch, 96 hidden, ~9k params)
  train_catch.py    catch task (from the gist, refactored)
  train_pong.py     pong w/ analytic-intercept supervision; --vy-max for the
                    anticipation-forcing variant
  train_maze.py     value-field maze solver w/ persistent state pool
  analyze.py        produces web/data.js (all figure data)
  export_and_fixtures.py  exports web/weights/*.json + .weights.js + fixtures
web/              the article (no dependencies, no build step)
  nca.js            the whole browser runtime (~150 lines)
  test_parity.js    node test: JS vs PyTorch state parity (~1e-7)
  games.js          JS ports of the three environments
  snap.py / interact_test.py  playwright screenshot + interaction checks
results/          checkpoints, training logs, analysis JSON
```

## Reproduce

```bash
cd train
python3 train_catch.py --steps 600 --device auto --out ../results/catch.pt
python3 train_pong.py  --steps 3000 --device auto --out ../results/pong.pt
python3 train_pong.py  --steps 3500 --vy-max 0.065 --urgency-t0 20 --urgency-tau 6 \
    --unroll-min 10 --unroll-max 16 --out ../results/pong_hard.pt
python3 train_maze.py  --steps 2500 --device auto --out ../results/maze.pt
python3 export_and_fixtures.py
python3 analyze.py            # writes web/data.js
node ../web/test_parity.js    # verify the browser runtime
```

Each model trains in 10–25 min on Apple-Silicon MPS.

## Key findings (details + live evidence in the article)

1. A ~9k-param local rule plays closed-loop Pong; skill scales with NCA
   updates per game tick (44% → 99% hit rate from 1 → 4 steps/tick) — the
   grid has a measurable "speed of thought." The fast-ball variant keeps
   converting bandwidth into skill past its training budget (76% → 86%).
2. Intercept supervision produces a *tracker*, not a predictor — even when
   ball vy exceeds paddle speed, models only shift partway toward prediction
   (bounce-imminent readout error vs intercept 0.51 → 0.48; never better than
   tracking). Most useful negative result of the project.
3. The hidden state is a real ballistic memory: blindfolded (ball obs blanked)
   for 16 of ~45 approach ticks, the standard model still returns 74% of balls
   (95% sighted; 35% at 24 ticks blind). Never trained with blinks.
4. The maze NCA is a learned value-iteration machine: a value wavefront at
   ~1 cell/step, zero-shot generalization to 4× larger boards (83-86% solve,
   given proportionally more steps).
5. Without persistent-state training the maze field tears itself apart past
   the training horizon (78% → 20% solve rate from 96 → 320 steps); a sample
   pool of long-lived states fixes it (≥86% out to 640 steps).
