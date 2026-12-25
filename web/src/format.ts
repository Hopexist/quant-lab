export const kb = (bytes: number): string => `${(bytes / 1000).toFixed(1)} kB`;
export const uj = (pj: number): string => `${(pj / 1e6).toFixed(1)} µJ`;
export const pct = (x: number, digits = 1): string => `${(100 * x).toFixed(digits)}%`;

const signed = (x: number, digits: number): string => {
  const text = Math.abs(x).toFixed(digits);
  return Number(text) === 0 ? text : (x < 0 ? "−" : "+") + text;
};

/** Accuracy change in percentage points with its 95% interval. */
export const points = (change: number, ci: [number, number]): string =>
  `${signed(100 * change, 2)} points (95% interval ${signed(100 * ci[0], 2)} to ${signed(100 * ci[1], 2)})`;
