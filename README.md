# quant-lab

**How far can you cut the bits before a small CNN breaks, which layers break first, and what would the hardware save?**

quant-lab quantizes small CNNs to INT8 and INT4 from scratch, runs them with integer arithmetic only, and reports what that costs in accuracy and saves in memory and estimated energy. The [web lab](https://hopexist.github.io/quant-lab/) runs the real integer model in your browser, so you can set the bits of each layer yourself.

![Change in test accuracy for every quantized run, with 95% intervals](docs/accuracy-change.svg)

"W4A8" means 4-bit weights and 8-bit activations. PTQ quantizes the trained model as it is. QAT retrains it briefly with rounding in the loop. "Ends at 8" keeps the first and last layers at 8 bits.

## Results

Every number below is generated from `results/` by `python -m quantlab.report`. A test fails if they drift apart.

<!-- training -->
- Fashion-MNIST CNN: 54,778 parameters, 30 of 30 planned epochs, seed 0. FP32 reaches 92.42% on 10,000 test images.
<!-- /training -->

Energy is **estimated**, not measured, and its 4-bit part is **extrapolated**. The three energy columns are per image. "No measurable change" means the 95% interval includes zero; it does not prove the models are equal.

<!-- tables -->
### Fashion-MNIST CNN

| Run | Test accuracy | Change, points (95% interval) | Verdict | Size, kB | Est. compute, µJ | Est. SRAM, µJ | Est. DRAM, µJ |
|---|---|---|---|---|---|---|---|
| FP32 | 92.42% |  | baseline | 218.7 | 8.58 | 2.32 | 35.11 |
| W8A8 per-tensor PTQ | 92.49% | +0.07 (-0.09 to +0.22) | no measurable change | 55.1 | 0.60 | 1.42 | 8.93 |
| W8A8 per-channel PTQ | 92.45% | +0.03 (-0.11 to +0.17) | no measurable change | 55.6 | 0.60 | 1.42 | 9.03 |
| W4A8 per-channel PTQ, ends at 8 | 92.34% | -0.08 (-0.31 to +0.16) | no measurable change | 44.1 | 0.42 | 1.39 | 7.19 |
| W4A8 per-tensor PTQ, ends at 8 | 92.13% | -0.29 (-0.56 to -0.02) | lower | 43.5 | 0.42 | 1.39 | 7.09 |
| W4A8 per-channel QAT | 92.10% | -0.32 (-0.61 to -0.03) | lower | 28.4 | 0.41 | 1.35 | 4.67 |
| W4A8 per-channel PTQ | 91.42% | -1.00 (-1.34 to -0.66) | lower | 28.4 | 0.41 | 1.35 | 4.67 |
| W4A8 per-tensor PTQ | 90.88% | -1.54 (-1.92 to -1.16) | lower | 27.8 | 0.41 | 1.35 | 4.57 |
| W4A4 per-channel PTQ, ends at 8 | 92.20% | -0.22 (-0.50 to +0.05) | no measurable change | 44.1 | 0.33 | 1.31 | 7.19 |
| W4A4 per-tensor PTQ, ends at 8 | 92.02% | -0.40 (-0.70 to -0.11) | lower | 43.5 | 0.33 | 1.31 | 7.09 |
| W4A4 per-channel QAT | 91.76% | -0.66 (-1.00 to -0.34) | lower | 28.4 | 0.32 | 1.27 | 4.67 |
| W4A4 per-channel PTQ | 91.11% | -1.31 (-1.69 to -0.93) | lower | 28.4 | 0.32 | 1.27 | 4.67 |
| W4A4 per-tensor PTQ | 90.83% | -1.59 (-1.99 to -1.20) | lower | 27.8 | 0.32 | 1.27 | 4.57 |
<!-- /tables -->

### Which layers break first

<!-- layers -->
- Fashion-MNIST CNN: 2 of 4 layers lose measurable validation accuracy when only their weights go to 4 bits: `conv1` (-0.48), `conv2` (-0.44).
<!-- /layers -->

### Mixing 4-bit and 8-bit layers

A greedy search starts from W8A8 and moves one layer at a time to 4-bit weights, taking the most estimated energy saved per point of validation accuracy lost. It keeps the last mix that is at most half a point below W8A8 on validation. Test images are used once, on that mix.

<!-- mixed -->
- Fashion-MNIST CNN: 3 of 4 layers at 4 bits. Test accuracy 92.24%, change -0.18 points (-0.44 to +0.08), no measurable change. Size 28.4 kB against 55.6 kB for W8A8, and estimated energy 6.4 µJ against 11.0 µJ.
<!-- /mixed -->

### How much does the QAT seed matter?

Retraining from the same float model with three seeds:

<!-- seeds -->
- Fashion-MNIST CNN, W4A4 per-channel: 91.76%, 91.58%, 91.63%. Mean 91.66%, standard deviation 0.09 points.
<!-- /seeds -->

### Would a larger array help?

<!-- arrays -->
| Model at W8A8 | Array | Est. cycles | Multipliers busy | Est. SRAM, µJ | Est. total, µJ |
|---|---|---|---|---|---|
| Fashion-MNIST CNN | 16 x 16 | 20,650 | 35% | 1.42 | 11.05 |
| Fashion-MNIST CNN | 32 x 32 | 13,624 | 13% | 0.81 | 10.43 |
| Fashion-MNIST CNN | 64 x 64 | 12,098 | 4% | 0.53 | 10.16 |
<!-- /arrays -->

### Does it really run without floats?

Yes. A test makes the engine fail if any float array appears between the pixels and the logits, and the integer engine is checked against the float simulation for every run:

<!-- engine -->
- Fashion-MNIST CNN: predictions agree on 99.8% or more of 500 images in all 12 runs, and no layer is off by more than 1 LSB on 64 images.
<!-- /engine -->

The browser engine is a TypeScript port. It must match the Python engine exactly on every logit of a fixed image set, for four different bit mixes.

## Run it

You need [uv](https://docs.astral.sh/uv/) and Node 24 or later. Training is much faster with an NVIDIA GPU.

```
uv sync
uv run pytest -q
uv run python -c "from torchvision import datasets as d; [f('data', train=t, download=True) for f in (d.FashionMNIST, d.CIFAR10) for t in (True, False)]"
uv run python -m quantlab.train --model fmnist-cnn --max-minutes 5
uv run python -m quantlab.train --model cifar-resnet20 --max-minutes 25
uv run python -m quantlab.train --model cifar-dscnn --max-minutes 25
uv run python -m quantlab.sweep     # writes results/
uv run python -m quantlab.extras    # mixed precision, QAT seeds, array sizes
uv run python -m quantlab.export    # writes web/public/data/
uv run python -m quantlab.report    # updates this file
cd web && npm ci && npm run dev
```

## Limits

- One training seed per model. The intervals cover which test images were drawn, not training luck.
- The energy model covers arithmetic, SRAM and DRAM on an idealised 45 nm chip. It reads the whole model from DRAM for every image, which is why memory dominates. [docs/METHOD.md](docs/METHOD.md) lists every assumption.
- Weight scales come from the largest weight. Better 4-bit scale choices exist and would probably lose less.
- Small image classifiers say little about large models.
- The browser engine covers conv and linear layers, which is all the Fashion-MNIST model needs. The CIFAR models run in Python only.

## What I would do next

1. Repeat the float training itself with several seeds, not only QAT.
2. Choose 4-bit weight scales by least squared error instead of the largest weight.
3. Learn the activation ranges during QAT instead of keeping them fixed.
