# quant-lab plan

**Question the project answers:** how far can you cut the bits before a small CNN breaks, which layers break first, and what would the hardware save?

**What makes it more than a library demo**
1. An integer-only inference engine that proves the quantized model runs without floats.
2. A cost model that separates arithmetic from memory traffic.
3. A web lab that runs the real integer model in the browser, so a visitor can set the bits per layer and watch accuracy respond.

## Models
| ID | Data | Shape | Role |
|---|---|---|---|
| `fmnist-cnn` | Fashion-MNIST | about 50k params, 3 conv + 1 FC | fast; used live in the browser |
| `cifar-resnet20` | CIFAR-10 | about 270k params, residual | main result; tests residual adds |
| `cifar-dscnn` | CIFAR-10 | depthwise-separable | stretch; per-tensor INT4 should struggle here |

## Experiment grid
- Precision: FP32, W8A8, W4A8, W4A4
- Weight granularity: per-tensor, per-channel
- Activation observer: min-max, percentile 99.9, MSE
- Method: post-training (PTQ) for all; quantization-aware training (QAT) for W4A8 and W4A4
- First and last layer: same precision, or held at 8 bits
- Sensitivity: one layer at a time to 4 bits, the rest at 8

Choose the observer on validation, then run only the winner on test. Do not run the full cross product.

## Phases
Minutes are for the 2-hour autorun. Each phase ends green, committed and pushed.

### 0. Scaffold (0-8)
Package layout, ruff, pyright, pytest, CI, Vite app, Pages workflow using `actions/deploy-pages`, `docs/` files.
**Done when:** CI passes and a placeholder page is live.

### 1. Data, models, training (8-22)
Loaders with fixed splits, both models, training with `--max-minutes`, best-checkpoint saving and resume. Start `cifar-resnet20` in the background as soon as the script works and keep building while it runs.
**Done when:** `fmnist-cnn` is at or above 90% validation accuracy and CIFAR training is running and logging.
**Cutoff:** at minute 50 use the best CIFAR checkpoint, whatever it is. Target 85%; report the real figure.

### 2. Quantizer core (22-38)
Scale and zero-point maths, three observers, per-tensor and per-channel, BN folding, fake-quant wrappers, PTQ calibration.
**Done when:** round-trip error is at most half a step inside the range, saturation and all-zero tensors are tested, and W8A8 PTQ is within about 1 point of FP32. A larger gap at 8 bits means a bug, so find it before moving on.

### 3. Integer engine (38-54)
NumPy conv, linear, pool, residual add and requantization using integers only. INT4 packing and unpacking.
**Done when:** each layer matches fake-quant within 1 LSB, predictions agree on at least 99.5% of 500 images, and a test proves no float dtype appears between input quantization and final logits.

### 4. Experiments and cost model (54-74)
Sweep, per-layer sensitivity, short QAT with straight-through estimator, paired bootstrap intervals. Cost model: MACs, model bytes, peak activation bytes, energy split into MAC / SRAM / DRAM, and cycles on an N x N systolic array (default 16 x 16).
**Done when:** `results/` holds every run, hand-computed MAC and byte counts match for one conv layer, and `docs/METHOD.md` lists every assumption.

### 5. Web lab (74-94)
Export packed weights, golden vectors and results. Port the integer engine to TypeScript in a Web Worker.
**Done when:** the TypeScript engine matches the Python golden vectors exactly, and these four views work:
1. **Bit dial.** Drag FP32 -> 8 -> 4 and see a layer's real weights snap to the grid, with the error shown.
2. **Mixed-precision bench.** Set 4 or 8 bits per layer of `fmnist-cnn`; the worker reruns a fixed 500-image subset and updates accuracy, bytes and estimated energy. Label the subset size.
3. **Tradeoff plot.** Accuracy against model size or estimated energy for every saved run, with intervals and the Pareto front marked.
4. **What broke.** Images FP32 gets right and INT4 gets wrong, with both sets of class scores.

### 6. UI/UX finish (94-110)
Use the frontend-design plugin. Direction: a bench instrument for number formats, not a SaaS dashboard. The quantization grid is the visual motif: rulings that get coarser as bits drop, across the whole page. One dominant control (the bit dial), one accent colour, tabular numerals, no card grid, no gradient hero.
- First screen shows the dial working on real data, with one sentence on what it is
- Motion only where it explains: weights sliding to their nearest level
- Loading, empty and error states; tooltips by hover, focus and touch
- Playwright screenshots at 390, 768 and 1440 px, light and dark. Look at them, list the five worst problems, fix them, repeat once.

**Done when:** no console errors, no horizontal scroll, keyboard-only use works, Lighthouse accessibility is 95 or higher (or an axe check is clean).

### 7. Review and ship (110-118)
Run the pr-review-toolkit agents on the full diff and fix real defects. README: question, one result chart, main table, how to run, limits, what I would do next. Confirm the live site.
**Done when:** tests and CI pass, the site loads, and `docs/PROGRESS.md` has the handoff.

## If time runs short
Cut in this order: `cifar-dscnn`, percentile observer, view 4, QAT for W4A8, dark theme. Never cut the integer engine, honest intervals, or the last phase.

## Stretch, only after phase 7 is green
1. `cifar-dscnn`, with per-tensor against per-channel at 4 bits
2. Greedy mixed-precision search: most energy saved per accuracy point lost, chosen on validation
3. Repeat QAT with 3 seeds and report the spread
4. Compare energy at 16 x 16, 32 x 32 and 64 x 64 arrays
