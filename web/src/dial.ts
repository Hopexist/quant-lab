import { loadBytes } from "./data";
import { $, cssVar, el, fitCanvas, radios, reducedMotion } from "./dom";
import { type Model, weightCount } from "./engine";
import { kb } from "./format";
import { levels, peak, snap } from "./snap";

const STOPS = [32, 8, 7, 6, 5, 4];
const SLIDE_MS = 450;
const START_LAYER = "conv2";

const stopName = (bits: number): string => (bits === 32 ? "FP32" : String(bits));

interface Cloud {
  x: Float32Array;
  /** Height of each mark, 0..1. A column is as tall as its share of the fullest column. */
  y: Float32Array;
}

/** Stack marks into a histogram with one column per level, or 121 where levels are finer. */
function stack(x: Float32Array, top: number, bits: number): Cloud {
  const bins = new Uint32Array(Math.min(121, 2 * levels(bits) + 1));
  const bin = (w: number): number => Math.round(((w / top + 1) / 2) * (bins.length - 1));
  for (const w of x) bins[bin(w)]++;
  const most = Math.max(...bins);
  const placed = new Uint32Array(bins.length);
  return { x, y: x.map((w) => placed[bin(w)]++ / most) };
}

const mix = (a: Float32Array, b: Float32Array, t: number): Float32Array =>
  a.map((v, i) => v + (b[i] - v) * t);

const gutter = (): number => $("#dial").getBoundingClientRect().left;

/** Lines at the real level positions. The page and the plot share these x values. */
function drawRulings(bits: number): void {
  const [ctx, width, height] = fitCanvas($<HTMLCanvasElement>("#rulings"));
  if (bits === 32) return;
  const n = levels(bits);
  const left = gutter();
  const pitch = (width - 2 * left) / (2 * n);
  ctx.fillStyle = cssVar("--ruling");
  const thick = Math.min(bits === 4 ? 2 : 1, pitch * 0.4);
  for (let i = -n; i <= n; i++) ctx.fillRect(width / 2 + i * pitch - thick / 2, 0, thick, height);
}

export async function startDial(model: Model): Promise<void> {
  const all = new Float32Array(await loadBytes("float_weights.bin"));
  const layers = new Map<string, Float32Array>();
  let offset = 0;
  for (const layer of model.layers) {
    const count = weightCount(layer);
    layers.set(layer.name, all.subarray(offset, offset + count));
    offset += count;
  }

  let layer = START_LAYER;
  let bits = reducedMotion.matches ? 4 : 32;
  let weights = layers.get(layer)!;
  let top = peak(weights);
  let frame = 0;

  const slider = el("input", {
    type: "range",
    min: 0,
    max: STOPS.length - 1,
    step: 1,
    "aria-label": "Bits per weight",
  });
  const marks = STOPS.map((b) => el("li", {}, stopName(b)));
  const canvas = el("canvas", { id: "cloud", role: "img" });
  const readout = el("dl", { class: "readout", "aria-live": "polite" });
  const chooser = radios(
    "dial-layer",
    "Layer",
    model.layers.map((l) => ({ value: l.name, label: l.name })),
    layer,
    (value) => {
      layer = value;
      weights = layers.get(layer)!;
      top = peak(weights);
      update(false);
    },
  );
  $("#dial-body").replaceChildren(
    el("div", { class: "rule" }, el("ol", { "aria-hidden": "true" }, ...marks), slider),
    canvas,
    readout,
    el("div", { class: "controls" }, chooser),
    el(
      "p",
      { class: "note" },
      "The dial uses one scale for the whole layer. The bench below gives each channel its own scale, which rounds more finely.",
    ),
  );

  const target = (): Cloud =>
    stack(bits === 32 ? weights : snap(weights, bits).snapped, top, bits);
  let shown = target();

  function draw({ x, y }: Cloud): void {
    const [ctx, width, height] = fitCanvas(canvas);
    const half = width / 2 - gutter();
    const base = height - 26;
    ctx.fillStyle = cssVar("--red");
    ctx.globalAlpha = bits === 32 ? 0.6 : 0.85;
    const tall = x.length < 1000 ? 5 : 2;
    const wide = bits === 32 ? tall : Math.max(tall, Math.min(16, (half / levels(bits)) * 0.3));
    x.forEach((v, i) => {
      ctx.fillRect(width / 2 + (v / top) * half - wide / 2, base - tall - y[i] * (base - 12), wide, tall);
    });
    ctx.globalAlpha = 1;
    ctx.fillStyle = cssVar("--ink");
    ctx.fillRect(0, base, width, 2);
    ctx.font = `15px ${getComputedStyle(document.body).fontFamily}`;
    ctx.textAlign = "center";
    ctx.fillText("0", width / 2, height - 6);
    ctx.textAlign = "left";
    ctx.fillText((-top).toFixed(2).replace("-", "−"), width / 2 - half, height - 6);
    ctx.textAlign = "right";
    ctx.fillText(top.toFixed(2), width / 2 + half, height - 6);
  }

  function slideTo(end: Cloud, animate: boolean): void {
    cancelAnimationFrame(frame);
    if (!animate || reducedMotion.matches) {
      shown = end;
      draw(end);
      return;
    }
    const start = shown;
    const began = performance.now();
    const tick = (now: number): void => {
      const t = Math.min(1, Math.max(0, (now - began) / SLIDE_MS));
      const eased = 1 - (1 - t) ** 3;
      shown = t === 1 ? end : { x: mix(start.x, end.x, eased), y: mix(start.y, end.y, eased) };
      draw(shown);
      if (t < 1) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
  }

  function describe(): void {
    const s = bits === 32 ? null : snap(weights, bits);
    const values = s ? `${2 * levels(bits) + 1}` : "Not limited";
    const facts = [
      ["Values allowed", values],
      ["Rounding error (RMS)", s ? `${(100 * s.relativeError).toFixed(1)}%` : "0%"],
      ["Weights rounded to zero", s ? `${(100 * s.zeroed).toFixed(1)}%` : "0%"],
      ["Weights in this layer", weights.length.toLocaleString("en")],
      ["Weight storage", kb((weights.length * bits) / 8)],
    ];
    readout.replaceChildren(
      ...facts.map(([k, v]) => el("div", {}, el("dt", {}, k), el("dd", {}, v))),
    );
    canvas.setAttribute(
      "aria-label",
      `The ${weights.length} weights of ${layer} on a number line, ${
        s ? `rounded to ${values} evenly spaced values` : "at full precision"
      }`,
    );
  }

  function update(animate = true): void {
    slider.value = String(STOPS.indexOf(bits));
    slider.setAttribute("aria-valuetext", bits === 32 ? "FP32, 32 bits" : `${bits} bits`);
    marks.forEach((m, i) => m.classList.toggle("on", STOPS[i] === bits));
    drawRulings(bits);
    describe();
    slideTo(target(), animate);
  }

  const setBits = (next: number): void => {
    if (next === bits) return;
    bits = next;
    update();
  };
  const redraw = (): void => {
    drawRulings(bits);
    draw(shown);
  };
  let touched = false;
  slider.addEventListener("input", () => {
    touched = true;
    setBits(STOPS[Number(slider.value)]);
  });
  addEventListener("resize", redraw);
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redraw);
  document.fonts.ready.then(redraw);
  update(false);
  // One demonstration on load, unless the visitor got there first.
  setTimeout(() => {
    if (!touched) setBits(4);
  }, 900);
}
