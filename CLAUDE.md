# quant-lab

Quantize small CNNs to INT8 and INT4 from scratch, then measure what it costs in accuracy and what it saves in memory and estimated hardware energy. Output: a tested Python package, reproducible result files, and a static web lab on GitHub Pages.

Read `PLAN.md` for the current phase before writing code. Read `docs/PROGRESS.md` first when resuming.

## Stack

* Python 3.12 managed by `uv`: PyTorch (training only), NumPy (integer engine), pytest, ruff, pyright
* Web in `web/`: Vite + TypeScript, no UI framework, no chart library. Charts are hand-built SVG/canvas.
* Deploy: GitHub Actions -> GitHub Pages. No server, no `gh-pages` branch.

## Commands

```
uv run pytest -q                    # tests, must stay under 60 s
uv run ruff check . && uv run pyright
uv run python -m quantlab.train --model fmnist-cnn --max-minutes 5
uv run python -m quantlab.sweep     # writes results/*.json
uv run python -m quantlab.export    # writes web/public/data/
cd web && npm run build && npm test
bash scripts/clock.sh               # elapsed / remaining in an autorun
```

## Layout

```
src/quantlab/  data.py models.py train.py fold.py quant.py observers.py
               fakequant.py qat.py intengine.py cost.py sweep.py export.py
tests/         mirrors src/quantlab
results/       committed JSON, one file per experiment, the source of every number
web/           static lab, reads web/public/data only
docs/          PROGRESS.md DECISIONS.md METHOD.md
```

## Quantization rules

* Write the quantizers ourselves. Do not use `torch.ao.quantization` (being removed from PyTorch). `torchao` may appear in tests as a reference only.
* Weights: symmetric, signed, zero-point 0, range [-127,127] at 8 bits and [-7,7] at 4 bits. Activations: asymmetric, unsigned.
* Bias: INT32 with scale `s_in * s_w`. Accumulators: INT32, with a test that computes the worst-case bound per layer.
* Fold BatchNorm into the conv before quantizing. Test that folded and unfolded FP32 logits match to 1e-4.
* Fake-quant is an approximation of integer inference. A layer counts as working only when `intengine.py`, using integer arithmetic alone, matches it within 1 LSB.
* Requantization uses an integer multiplier plus right shift, never a float multiply.
* Residual adds need both inputs rescaled to one output scale. This is the usual bug, so test it on its own.
* INT4 weights are stored packed, two per byte. Report the real packed size, including scales, zero-points and biases.

## Measurement rules

* Split training data into train and validation. Calibrate on train images, choose settings on validation, use the test set only for final reported numbers.
* Each result file records seed, git SHA, model, bit widths, granularity, observer, calibration count, sample count and timestamp.
* Compare FP32 and quantized models on the same images and report a paired bootstrap 95% interval for the accuracy change. If it includes 0, say "no measurable change".
* Every number in the README and web app is read from `results/`. Never type one by hand, and never invent, round favourably or drop a bad result. A failed experiment is reported as failed.
* If training was cut short, state the FP32 baseline and epochs reached.

## Hardware cost rules

* This is an estimate, never a measurement. Label it "estimated" everywhere it appears.
* Constants live in one table in `cost.py`, each with a source. Base set is Horowitz, ISSCC 2014, 45 nm, in pJ: add INT8 0.03, INT32 0.1, FP32 0.9; multiply INT8 0.2, INT32 3.1, FP32 3.7; 32-bit read from 8 KB SRAM 5, from DRAM 640.
* INT4 is not in that table. Derive it (multiply scales with bits squared, add with bits) and tag it `extrapolated` in code, JSON and UI.
* Report compute and memory-access energy separately, and state the assumed access counts.

## Code rules

* Type hints on public functions. Shapes in comments where they are not obvious.
* Small functions, no speculative abstraction, no dead code.
* Seed everything. Heavy training never runs in tests or CI.
* Never commit datasets, checkpoints over 5 MB, secrets or `.autorun/`.

## Git

* Conventional commits, one logical change each. Run tests and ruff first. Push to `origin main` after every green commit.
* Never force-push, rewrite pushed history, change remotes, or touch any other repository.

## Web rules

* Use the frontend-design plugin for any visual work, and playwright to check it at 390, 768 and 1440 px.
* WCAG AA contrast, full keyboard use, visible focus, `prefers-reduced-motion` respected, no information carried by colour alone.
* Under 3 MB first load. Inference runs in a Web Worker.
