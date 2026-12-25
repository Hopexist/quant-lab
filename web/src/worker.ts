import { loadBytes, loadModel } from "./data";
import { argmax, type Bits, type Model, runLayer, unpack } from "./engine";

export type Request = { id: number; bits: Bits[] };
export type Reply =
  | { type: "progress"; id: number; done: number }
  | { type: "result"; id: number; correct: number; ms: number }
  | { type: "error"; message: string };

const BATCH = 50;
const post = (reply: Reply): void => self.postMessage(reply);

interface Loaded {
  model: Model;
  blob: Uint8Array;
  images: Uint8Array;
  labels: Uint8Array;
}

async function load(): Promise<Loaded> {
  const [model, blob, images, labels] = await Promise.all([
    loadModel(),
    loadBytes("weights.bin"),
    loadBytes("images.bin"),
    loadBytes("labels.bin"),
  ]);
  const bytes = (b: ArrayBuffer): Uint8Array => new Uint8Array(b);
  return { model, blob: bytes(blob), images: bytes(images), labels: bytes(labels) };
}

const loaded = load();
let latest = 0;
/** Outputs kept per batch and layer, so a change to one layer reuses everything before it. */
const cache = new Map<string, { bits: string; out: Uint8Array }>();

async function run({ id, bits }: Request): Promise<void> {
  const { model, blob, images, labels } = await loaded;
  const weights = model.layers.map((layer, i) => unpack(blob, layer, bits[i]));
  const size = images.length / model.subset;
  const began = performance.now();
  let correct = 0;
  for (let start = 0; start < model.subset; start += BATCH) {
    const n = Math.min(BATCH, model.subset - start);
    let x = images.subarray(start * size, (start + n) * size);
    model.layers.forEach((layer, i) => {
      const key = `${start}/${i}`;
      const prefix = bits.slice(0, i + 1).join();
      let hit = cache.get(key);
      if (hit?.bits !== prefix) {
        hit = { bits: prefix, out: runLayer(layer, bits[i], weights[i], x, n) };
        cache.set(key, hit);
      }
      x = hit.out;
    });
    const classes = model.classes.length;
    for (let i = 0; i < n; i++) if (argmax(x, i * classes, classes) === labels[start + i]) correct++;
    post({ type: "progress", id, done: start + n });
    await new Promise((resolve) => setTimeout(resolve)); // let a newer request in
    if (id !== latest) return;
  }
  post({ type: "result", id, correct, ms: performance.now() - began });
}

self.onmessage = (event: MessageEvent<Request>) => {
  latest = event.data.id;
  run(event.data).catch((e: unknown) =>
    post({ type: "error", message: e instanceof Error ? e.message : String(e) }),
  );
};
