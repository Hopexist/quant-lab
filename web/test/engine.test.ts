import { expect, test } from "vitest";
import { requantize, totals } from "../src/engine";
import { snap } from "../src/snap";
import { model, runs } from "./golden";

test("requantize rounds half up and clamps", () => {
  expect(requantize(-6, 1, 4, 10, 255)).toBe(9);
  expect(requantize(-5, 1, 4, 10, 255)).toBe(9);
  expect(requantize(6, 1, 4, 10, 255)).toBe(12);
  expect(requantize(-1e6, 1, 4, 10, 255)).toBe(0);
  expect(requantize(1e6, 1, 4, 10, 255)).toBe(255);
});

test.each([
  [8, "fmnist-cnn_w8a8_per-channel_ptq"],
  [4, "fmnist-cnn_w4a8_per-channel_ptq"],
] as const)("bench totals at %i bits equal the saved run", (bits, name) => {
  const saved = runs.runs.find((r) => r.name === name)!;
  const t = totals(model, model.layers.map(() => bits));
  expect(t.bytes).toBe(saved.bytes);
  expect(t.energyPj).toBeCloseTo(saved.total_pj, 3);
});

test("snapping lands on the grid with at most half a step of error", () => {
  const w = Float32Array.from({ length: 999 }, (_, i) => Math.sin(i * 1.7) * 0.4);
  const coarse = snap(w, 4);
  coarse.snapped.forEach((v, i) => expect(Math.abs(v - w[i])).toBeLessThanOrEqual(coarse.step / 2 + 1e-7));
  expect(new Set(coarse.snapped).size).toBeLessThanOrEqual(15);
  expect(snap(w, 8).relativeError).toBeLessThan(coarse.relativeError);
});
