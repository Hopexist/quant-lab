import { readFileSync } from "node:fs";
import { expect, test } from "vitest";
import type { Runs } from "../src/data";
import { type Bits, type Model, runLayer, unpack } from "../src/engine";

const read = (name: string): Buffer => readFileSync(new URL(`../public/data/${name}`, import.meta.url));
export const model: Model = JSON.parse(read("model.json").toString());
const blob = new Uint8Array(read("weights.bin"));
const images = new Uint8Array(read("images.bin"));
export const runs: Runs = JSON.parse(read("runs.json").toString());

interface Golden {
  bits: Bits[];
  logits: string;
  activations: Record<string, string>;
}
const golden: Golden[] = JSON.parse(readFileSync(new URL("golden.json", import.meta.url), "utf8"));
const bytes = (b64: string): Uint8Array => new Uint8Array(Buffer.from(b64, "base64"));

function run(bits: Bits[], n: number): Uint8Array[] {
  let x: Uint8Array = images.subarray(0, (n * images.length) / model.subset);
  return model.layers.map((l, i) => (x = runLayer(l, bits[i], unpack(blob, l, bits[i]), x, n)));
}

/** One golden case per test file, so vitest runs them in parallel. */
export function checkGolden(index: number): void {
  const { bits, logits, activations } = golden[index];
  test(`bits ${bits}: every activation of two images equals Python's`, () => {
    run(bits, 2).forEach((out, i) => {
      expect(out).toEqual(bytes(activations[model.layers[i].name]));
    });
  });
  test(`bits ${bits}: logits of all 500 images equal Python's`, () => {
    expect(Buffer.from(run(bits, model.subset).at(-1)!).equals(bytes(logits))).toBe(true);
  }, 30_000);
}
