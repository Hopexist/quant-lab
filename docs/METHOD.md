# Method and assumptions

## Data
- Fashion-MNIST and CIFAR-10. 5,000 training images are held out for validation with a fixed seed (1234).
- Calibration uses 512 training images. Observers and QAT epochs are chosen on validation. Test images are used only for the final figures.
- Models take pixel / 255 with no mean or std, so the first layer reads the raw 8-bit pixel at every precision.

## Quantization
- Weights: symmetric, signed, zero-point 0, range [-127, 127] or [-7, 7]. The scale is the largest absolute weight, per output channel or per tensor.
- Activations: asymmetric, unsigned, one grid per op output, always containing 0. ReLU is merged into the output clamp.
- Biases: INT32 with scale `s_in * s_w`. A weight scale is raised only if its bias would otherwise pass 2^30.
- Rounding is `floor(x + 0.5)` everywhere, in Python and TypeScript.
- Logits are always 8-bit and always use the min-max observer. Clipping or 4-bit logits would create ties between classes.
- "First and last layer at 8 bits" means their weights and their input activations.
- W4A8 means 4-bit weights and 8-bit activations.
- Observers: min-max; percentile (drops the most extreme 0.1% at each end); MSE (the shrink factor, out of 80, with the least squared error).
- QAT starts from the PTQ model with BatchNorm already folded, uses a straight-through estimator and keeps activation grids fixed. The epoch with the best validation accuracy is kept, and epoch 0 is the PTQ model.

## Integer engine
- Requantization is `(acc * m + 2^(n-1)) >> n` with `m < 2^22` and `n <= 50`. With accumulators below 2^31 every product stays under 2^53, so JavaScript numbers give the same result as INT64.
- A residual add scales both inputs by integer multipliers on one shared shift, sums them, then rounds once.
- Lowering a model fails if the worst-case accumulator of any layer does not fit INT32.
- Test accuracy comes from fake-quant on the GPU. TF32 convolutions are turned off, because their rounding is coarse enough to change results. Each result file also records how often the integer engine agrees with it on 500 validation images, and the largest per-layer difference in LSB on 64 images when both get the same integer inputs. A test fails if any saved run is off by more than 1 LSB or agrees on fewer than 99.5% of images.

## Statistics
- The accuracy change is paired on the same test images, with a percentile bootstrap 95% interval from 10,000 replicates.
- If the interval includes 0 the change is reported as "no measurable change". That does not prove the models are equal.
- Intervals cover the sampling of test images only, not training randomness: each model was trained with one seed. They are not corrected for the number of comparisons.

## Hardware cost: estimated, never measured
Constants are from Horowitz, ISSCC 2014, 45 nm, in pJ:

| Operation | INT8 | INT32 | FP32 |
|---|---|---|---|
| Add | 0.03 | 0.1 | 0.9 |
| Multiply | 0.2 | 3.1 | 3.7 |

A 32-bit read costs 5 pJ from 8 KB SRAM and 640 pJ from DRAM. INT4 is **extrapolated**, because the source has no 4-bit row: multiply energy scales with the product of the operand widths (4x4 bits 0.05 pJ, 4x8 bits 0.1 pJ) and add energy with width (0.015 pJ).

Assumed per inference:
- **Compute.** One multiply and one accumulate per MAC. The accumulate is INT32 for quantized models, so the INT4 add is listed but not used. Each quantized output value also costs one INT32 multiply and one INT32 add to requantize. A residual add costs two of each. ReLU, clamping, shifts and control cost nothing.
- **DRAM.** Every stored model byte is read once, and so is the 8-bit input image. Activations never leave the chip. Batch size is 1. A larger batch or a warm on-chip weight buffer would shrink this term, which is the largest one here.
- **SRAM.** Model bytes are written once and read once. Every kernel window reads all of its inputs again, once per column tile, because no line buffer is assumed. INT32 (or FP32) partial sums are written once per row tile and read back for every tile after the first. Outputs are written once. A write costs the same as a read, and energy scales with bits moved. The 8 KB figure is used although the real buffers would be larger, so SRAM energy is optimistic.
- **Array.** Weight-stationary, N x N, 16 x 16 by default. A layer needs `ceil(fan_in / N) * ceil(channels / N)` tiles (a depthwise layer needs one column tile per channel, because its channels cannot share inputs), each taking `N + positions + 2N - 2` cycles. The array is the same size at every precision, so cycles do not fall with bits, and stalls are ignored.

**Model size** is the real packed size: weights at 4 or 8 bits, INT32 biases, a 4-byte multiplier and 1-byte shift per scale, and 1 byte per zero-point. Multiplier and shift replace the float scales. FP32 size is the folded model at 4 bytes per value.

**Peak activation bytes** is the most activation memory alive at once when each value is kept until its last use.
