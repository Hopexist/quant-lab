/** Rounding a layer's float weights to a symmetric grid, as quant.py does per tensor. */

export interface Snap {
  step: number;
  snapped: Float32Array;
  /** Root-mean-square error divided by the root-mean-square weight. */
  relativeError: number;
  /** Share of weights that were not zero and became zero. */
  zeroed: number;
}

export const levels = (bits: number): number => 2 ** (bits - 1) - 1;

export function peak(weights: Float32Array): number {
  let top = 0;
  for (const w of weights) top = Math.max(top, Math.abs(w));
  return top;
}

export function snap(weights: Float32Array, bits: number): Snap {
  const limit = levels(bits);
  const step = peak(weights) / limit;
  const snapped = new Float32Array(weights.length);
  let error = 0;
  let power = 0;
  let zeroed = 0;
  weights.forEach((w, i) => {
    const q = Math.min(limit, Math.max(-limit, Math.floor(w / step + 0.5)));
    snapped[i] = q * step;
    error += (q * step - w) ** 2;
    power += w * w;
    if (q === 0 && w !== 0) zeroed++;
  });
  return { step, snapped, relativeError: Math.sqrt(error / power), zeroed: zeroed / weights.length };
}
