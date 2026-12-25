/** Integer-only inference. A port of src/quantlab/intengine.py for conv and linear layers. */

export type Bits = 4 | 8;

export interface Cost {
  macs: number;
  bytes: number;
  cycles: number;
  compute_pj: number;
  sram_pj: number;
  dram_pj: number;
}

export interface Variant {
  offset: number;
  length: number;
  bias: number[];
  mult: number[];
  shift: number[];
  cost: Cost;
}

type Shape = [channels: number, height: number, width: number];

export interface Layer {
  name: string;
  kind: "conv" | "linear";
  cin: number;
  cout: number;
  k: number;
  stride: number;
  in: Shape;
  out: Shape;
  zpIn: number;
  zpOut: number;
  qmax: number;
  variants: Record<Bits, Variant>;
}

export interface Model {
  layers: Layer[];
  classes: string[];
  subset: number;
  inputDramPj: number;
  fp32: { accuracy: number; bytes: number; energyPj: number };
}

export const weightCount = (l: Layer): number => l.cin * l.cout * l.k * l.k;

/** Weights as signed bytes. 4-bit weights are stored two per byte, low nibble first. */
export function unpack(blob: Uint8Array, layer: Layer, bits: Bits): Int8Array {
  const { offset, length } = layer.variants[bits];
  const stored = blob.subarray(offset, offset + length);
  const out = new Int8Array(weightCount(layer));
  if (bits === 8) {
    out.set(stored); // wraps 0..255 to -128..127
    return out;
  }
  for (let i = 0; i < out.length; i++) {
    const nibble = (stored[i >> 1] >> (i & 1 ? 4 : 0)) & 15;
    out[i] = nibble > 7 ? nibble - 16 : nibble;
  }
  return out;
}

/**
 * floor((acc * m + 2^(n-1)) / 2^n) + zero-point, clamped. The exporter guarantees the
 * numerator is below 2^53, so every step is an exact integer in a JavaScript number.
 */
export function requantize(
  acc: number,
  m: number,
  divisor: number, // 2^n
  zp: number,
  qmax: number,
): number {
  const q = Math.floor((acc * m + divisor / 2) / divisor) + zp;
  return q < 0 ? 0 : q > qmax ? qmax : q;
}

/** Run one layer on `n` images. Input and output are unsigned grids, laid out N, C, H, W. */
export function runLayer(
  layer: Layer,
  bits: Bits,
  weights: Int8Array,
  input: Uint8Array,
  n: number,
): Uint8Array {
  const [ci, hi, wi] = layer.in;
  const [co, ho, wo] = layer.out;
  // A linear layer is a 1x1 conv over a 1x1 image with every input as a channel.
  const linear = layer.kind === "linear";
  const channels = linear ? ci * hi * wi : ci;
  const [h, w] = linear ? [1, 1] : [hi, wi];
  const { k, stride, zpIn, zpOut, qmax } = layer;
  const { bias, mult, shift } = layer.variants[bits];
  const pad = k >> 1;
  const [ph, pw] = [h + 2 * pad, w + 2 * pad];
  const inSize = channels * h * w;
  const area = ho * wo;
  const outSize = co * area;
  const fanIn = channels * k * k;
  const padded = new Int32Array(channels * ph * pw);
  const window = new Int32Array(fanIn);
  const divisors = shift.map((n) => 2 ** n);
  const out = new Uint8Array(n * outSize);

  for (let image = 0; image < n; image++) {
    let from = image * inSize;
    for (let c = 0; c < channels; c++)
      for (let y = 0; y < h; y++) {
        let to = (c * ph + y + pad) * pw + pad;
        for (let x = 0; x < w; x++) padded[to++] = input[from++] - zpIn;
      }
    for (let position = 0; position < area; position++) {
      const top = Math.floor(position / wo) * stride;
      const left = (position % wo) * stride;
      let i = 0;
      for (let c = 0; c < channels; c++)
        for (let dy = 0; dy < k; dy++) {
          const row = (c * ph + top + dy) * pw + left;
          for (let dx = 0; dx < k; dx++) window[i++] = padded[row + dx];
        }
      for (let o = 0; o < co; o++) {
        const acc = dot(weights, o * fanIn, window) + bias[o];
        const at = image * outSize + o * area + position;
        out[at] = requantize(acc, mult[o], divisors[o], zpOut, qmax);
      }
    }
  }
  return out;
}

/** Dot product in four partial sums. Integer addition is exact, so the order is irrelevant. */
function dot(weights: Int8Array, at: number, x: Int32Array): number {
  const end = x.length & ~3;
  let a = 0, b = 0, c = 0, d = 0;
  for (let i = 0; i < end; i += 4) {
    a = (a + weights[at + i] * x[i]) | 0;
    b = (b + weights[at + i + 1] * x[i + 1]) | 0;
    c = (c + weights[at + i + 2] * x[i + 2]) | 0;
    d = (d + weights[at + i + 3] * x[i + 3]) | 0;
  }
  for (let i = end; i < x.length; i++) a += weights[at + i] * x[i];
  return a + b + c + d;
}

export function argmax(values: ArrayLike<number>, start: number, count: number): number {
  let best = 0;
  for (let i = 1; i < count; i++) if (values[start + i] > values[start + best]) best = i;
  return best;
}

/** Stored bytes and estimated energy of a bit choice. Costs come from Python's cost.py. */
export function totals(model: Model, bits: Bits[]): { bytes: number; energyPj: number } {
  let bytes = 0;
  let energyPj = model.inputDramPj;
  model.layers.forEach((layer, i) => {
    const c = layer.variants[bits[i]].cost;
    bytes += c.bytes;
    energyPj += c.compute_pj + c.sram_pj + c.dram_pj;
  });
  return { bytes, energyPj };
}
