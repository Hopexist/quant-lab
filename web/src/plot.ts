import { type Axis, MODEL_NAMES, pareto, type Run, type Runs, type SensitivityRow } from "./data";
import { $, el, radios, svg } from "./dom";
import { kb, pct, points, uj } from "./format";

const LAYER_NAMING: Record<string, string> = {
  "fmnist-cnn": "Layers run from input at the top to output at the bottom.",
  "cifar-resnet20":
    "Layers run from input at the top to output at the bottom. s2b1_a is stage 2, block 1, first conv; b is the second conv and skip is the shortcut.",
  "cifar-dscnn":
    "Layers run from input at the top to output at the bottom. dw layers filter each channel alone (depthwise) and pw layers mix channels (pointwise).",
};
const tip = $("#tip");
let place = (): void => {};

/** One tooltip for hover, keyboard focus and touch. Escape closes it. */
function attachTip(mark: SVGElement, text: string): void {
  const show = (): void => {
    tip.textContent = text;
    tip.hidden = false;
    place = move;
    move();
  };
  const move = (): void => {
    const box = mark.getBoundingClientRect();
    const own = tip.getBoundingClientRect();
    const left = Math.min(innerWidth - own.width - 8, Math.max(8, box.left + box.width / 2 - own.width / 2));
    const above = box.top - own.height - 8;
    tip.style.left = `${left}px`;
    tip.style.top = `${above > 8 ? above : box.bottom + 8}px`;
  };
  const hide = (): void => {
    tip.hidden = true;
  };
  mark.addEventListener("pointerenter", show);
  mark.addEventListener("pointerleave", (e) => {
    if (e.pointerType === "mouse") hide();
  });
  mark.addEventListener("click", show);
  mark.addEventListener("focus", show);
  mark.addEventListener("blur", hide);
}
window.addEventListener("keydown", (e) => {
  if (e.key === "Escape") tip.hidden = true;
});
// Tabbing to a mark scrolls it into view, so a focused mark keeps its tip and the tip follows.
addEventListener(
  "scroll",
  () => {
    if (document.activeElement?.classList.contains("mark")) place();
    else tip.hidden = true;
  },
  { passive: true },
);
addEventListener("pointerdown", (e) => {
  if (!(e.target instanceof Element && e.target.closest(".mark"))) tip.hidden = true;
});

const precision = (r: Run): string => (r.w_bits === 32 ? "FP32" : `W${r.w_bits}A${r.a_bits}`);

function describe(r: Run): string {
  if (r.method === "float") return "FP32";
  return [
    precision(r),
    r.granularity,
    r.method === "qat" ? "retrained (QAT)" : "no retraining (PTQ)",
    ...(r.first_last_8bit ? ["first and last layer at 8 bits"] : []),
  ].join(", ");
}

function detail(r: Run): string {
  const change = r.change === undefined || !r.ci95 ? [] : [`Change: ${points(r.change, r.ci95)}, ${r.verdict}`];
  return [
    describe(r),
    `Accuracy: ${pct(r.accuracy, 2)}`,
    ...change,
    `Size: ${kb(r.bytes)}`,
    `Estimated energy: ${uj(r.total_pj)}${r.extrapolated ? ", 4-bit part extrapolated" : ""}`,
  ].join("\n");
}

function shape(r: Pick<Run, "w_bits" | "a_bits" | "granularity">, x: number, y: number): SVGElement {
  const open = r.granularity === "per-tensor" ? " open" : "";
  const attrs = { class: `shape${open}` };
  if (r.w_bits === 32) return svg("path", { ...attrs, d: `M${x} ${y - 8}l8 8l-8 8l-8 -8z` });
  if (r.w_bits === 8) return svg("circle", { ...attrs, cx: x, cy: y, r: 6 });
  if (r.a_bits === 8) return svg("rect", { ...attrs, x: x - 5.5, y: y - 5.5, width: 11, height: 11 });
  return svg("path", { ...attrs, d: `M${x} ${y - 7}l7.5 13h-15z` });
}

function keyItem(label: string, w_bits: number, a_bits: number, granularity: Run["granularity"]): HTMLElement {
  const icon = svg("svg", { viewBox: "0 0 20 20", "aria-hidden": "true", class: "mark" });
  icon.append(shape({ w_bits, a_bits, granularity }, 10, 10));
  return el("li", {}, icon, label);
}

function niceTicks(lo: number, hi: number, count: number): number[] {
  const raw = (hi - lo) / count;
  const base = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * base).find((s) => s >= raw) ?? raw;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(v);
  return out;
}

function scatter(runs: Run[], axis: Axis, width: number): SVGSVGElement {
  const height = Math.max(340, Math.min(480, width * 0.5));
  const [left, right, top, bottom] = [58, 24, 20, 52];
  const fp32 = runs.find((r) => r.method === "float")!;
  const range = (r: Run): [number, number] =>
    r.ci95 ? [fp32.accuracy + r.ci95[0], fp32.accuracy + r.ci95[1]] : [r.accuracy, r.accuracy];
  const lo = Math.min(...runs.map((r) => range(r)[0]));
  const hi = Math.max(...runs.map((r) => range(r)[1]));
  const margin = (hi - lo) * 0.06;
  const costs = runs.map((r) => Math.log(r[axis]));
  const [cMin, cMax] = [Math.min(...costs) - 0.12, Math.max(...costs) + 0.12];
  const x = (v: number): number => left + ((Math.log(v) - cMin) / (cMax - cMin)) * (width - left - right);
  const y = (v: number): number =>
    top + ((hi + margin - v) / (hi - lo + 2 * margin)) * (height - top - bottom);

  const chart = svg("svg", { class: "chart", viewBox: `0 0 ${width} ${height}`, role: "group", "aria-label": "Accuracy against cost for each run" });
  for (const t of niceTicks(lo - margin, hi + margin, 5)) {
    chart.append(svg("line", { class: "grid", x1: left, x2: width - right, y1: y(t), y2: y(t) }));
    chart.append(svg("text", { x: left - 8, y: y(t) + 5, "text-anchor": "end" }, pct(t, hi - lo < 0.05 ? 1 : 0)));
  }
  const unit = axis === "bytes" ? 1000 : 1e6;
  const [a, b] = [Math.exp(cMin) / unit, Math.exp(cMax) / unit];
  const candidates = [1, 2, 3, 5, 7].flatMap((m) => [0.1, 1, 10, 100, 1000].map((p) => m * p));
  let previous = -Infinity;
  for (const t of candidates.filter((t) => t >= a && t <= b).sort((p, q) => p - q)) {
    if (x(t * unit) - previous < 44) continue;
    previous = x(t * unit);
    chart.append(svg("line", { class: "grid", x1: previous, x2: previous, y1: top, y2: height - bottom }));
    chart.append(svg("text", { x: previous, y: height - bottom + 20, "text-anchor": "middle" }, String(t)));
  }
  chart.append(svg("line", { class: "axis", x1: left, x2: width - right, y1: height - bottom, y2: height - bottom }));
  const title = axis === "bytes" ? "Model size in kB, log scale" : "Estimated energy per image in µJ, log scale";
  chart.append(svg("text", { x: (left + width - right) / 2, y: height - 8, "text-anchor": "middle" }, title));

  const front = pareto(runs, axis);
  chart.append(svg("polyline", { class: "front", points: front.map((r) => `${x(r[axis])},${y(r.accuracy)}`).join(" ") }));
  // Runs that land on the same point share one mark, so none is hidden under another.
  const spots = Map.groupBy(runs, (r) => `${r[axis]} ${r.accuracy}`);
  for (const group of [...spots.values()].sort((p, q) => q[0][axis] - p[0][axis])) {
    const [cx, cy] = [x(group[0][axis]), y(group[0].accuracy)];
    const best = group.some((r) => front.includes(r));
    const text = group.map(detail).join("\n\n") + (best ? "\nNo run is both cheaper and more accurate" : "");
    const mark = svg("g", { class: `mark${best ? " best" : ""}`, tabindex: 0, role: "img", "aria-label": text });
    for (const r of group) {
      const [from, to] = range(r);
      mark.append(svg("line", { class: "bar", x1: cx, x2: cx, y1: y(from), y2: y(to) }), shape(r, cx, cy));
    }
    mark.append(svg("circle", { cx, cy, r: 14, fill: "transparent" }));
    if (group.some((r) => r.method === "qat")) mark.append(svg("text", { class: "name", x: cx - 12, y: cy + 5, "text-anchor": "end" }, "QAT"));
    attachTip(mark, text);
    chart.append(mark);
  }
  return chart;
}

function runTable(runs: Run[]): HTMLElement {
  const heads = ["Run", "Accuracy", "Change against FP32", "Size", "Compute", "SRAM", "DRAM", "Total"];
  const rows = [...runs].sort((a, b) => b.accuracy - a.accuracy).map((r) =>
    el(
      "tr",
      {},
      el("th", { scope: "row" }, describe(r)),
      ...[
        pct(r.accuracy, 2),
        r.change === undefined || !r.ci95 ? "Baseline" : `${points(r.change, r.ci95)}, ${r.verdict}`,
        kb(r.bytes),
        uj(r.compute_pj),
        uj(r.sram_pj),
        uj(r.dram_pj),
        uj(r.total_pj) + (r.extrapolated ? ", 4-bit part extrapolated" : ""),
      ].map((v) => el("td", {}, v)),
    ),
  );
  return el(
    "details",
    {},
    el("summary", {}, "Show every run as a table"),
    el(
      "div",
      { class: "scroll", tabindex: 0, role: "region", "aria-label": "All runs" },
      el(
        "table",
        {},
        el("caption", { class: "sr" }, "Every run. Energy columns are estimated, in microjoules per image."),
        el("thead", {}, el("tr", {}, ...heads.map((h, i) => el("th", { scope: "col" }, i > 3 ? `${h} energy, estimated` : h)))),
        el("tbody", {}, ...rows),
      ),
    ),
  );
}

function sensitivityChart(rows: SensitivityRow[], width: number): SVGSVGElement {
  const [left, right, top, rowHeight] = [width < 500 ? 76 : 110, 20, 14, 28];
  const bottom = top + rows.length * rowHeight;
  const lo = Math.min(...rows.map((r) => r.ci95[0]), -0.001);
  const hi = Math.max(...rows.map((r) => r.ci95[1]), 0.001);
  const x = (v: number): number => left + ((v - lo) / (hi - lo)) * (width - left - right);
  const chart = svg("svg", { class: "chart", viewBox: `0 0 ${width} ${bottom + 48}`, role: "group", "aria-label": "Accuracy change for each layer" });
  for (const t of niceTicks(lo * 100, hi * 100, width < 500 ? 3 : 6)) {
    const at = x(t / 100);
    chart.append(svg("line", { class: Math.abs(t) < 1e-9 ? "axis" : "grid", x1: at, x2: at, y1: top, y2: bottom, "stroke-width": Math.abs(t) < 1e-9 ? 2 : 1 }));
    chart.append(svg("text", { x: at, y: bottom + 18, "text-anchor": "middle" }, String(Math.round(t * 100) / 100).replace("-", "−")));
  }
  chart.append(svg("text", { x: (left + width - right) / 2, y: bottom + 40, "text-anchor": "middle" }, "Accuracy change, percentage points"));
  rows.forEach((r, i) => {
    const cy = top + (i + 0.5) * rowHeight;
    const clear = r.verdict !== "no measurable change";
    const text = `${r.layer} at 4 bits\n${points(r.change, r.ci95)}\n${r.verdict === "lower" ? "Lower accuracy" : r.verdict === "higher" ? "Higher accuracy" : "No measurable change"}`;
    chart.append(svg("text", { class: "name", x: left - 10, y: cy + 5, "text-anchor": "end" }, r.layer));
    const mark = svg("g", { class: `mark${clear ? " best" : ""}`, tabindex: 0, role: "img", "aria-label": text });
    mark.append(
      svg("rect", { x: x(r.ci95[0]) - 6, y: cy - 12, width: x(r.ci95[1]) - x(r.ci95[0]) + 12, height: 24, fill: "transparent" }),
      svg("line", { class: "bar", x1: x(r.ci95[0]), x2: x(r.ci95[1]), y1: cy, y2: cy }),
      svg("circle", { class: `shape${clear ? "" : " open"}`, cx: x(r.change), cy, r: 5 }),
    );
    attachTip(mark, text);
    chart.append(mark);
  });
  return chart;
}

/** Redraw at the real pixel width, so text keeps its size on every screen. */
function onWidth(host: Element, draw: (width: number) => void): void {
  let last = 0;
  new ResizeObserver(([entry]) => {
    const width = Math.round(entry.contentRect.width);
    if (width === last || width === 0) return;
    last = width;
    draw(width);
  }).observe(host);
}

export function startPlots({ runs, sensitivity, constants, counts }: Runs): void {
  for (const key of ["test", "val"] as const) {
    $(`[data-count=${key}]`).textContent = counts[key].toLocaleString("en");
  }
  const models = Object.keys(MODEL_NAMES).filter((m) => runs.some((r) => r.model === m));
  let model = models.includes("cifar-resnet20") ? "cifar-resnet20" : models[0];
  let axis: Axis = "bytes";
  const plot = el("div");
  const table = el("div");
  const layers = el("div");
  const naming = el("p", { class: "note" });
  const baseline = el("p", { class: "note" });

  const drawPlot = (width: number): void =>
    plot.replaceChildren(scatter(runs.filter((r) => r.model === model), axis, width));
  const drawLayers = (width: number): void =>
    layers.replaceChildren(sensitivityChart(sensitivity[model] ?? [], width));
  const refresh = (): void => {
    const own = runs.filter((r) => r.model === model);
    const fp32 = own.find((r) => r.method === "float")!;
    drawPlot(plot.clientWidth);
    drawLayers(layers.clientWidth);
    table.replaceChildren(runTable(own));
    baseline.textContent = `The FP32 ${MODEL_NAMES[model]} reaches ${pct(fp32.accuracy, 2)} after ${fp32.epochs_reached} training epochs.`;
    naming.textContent = LAYER_NAMING[model];
    document.querySelectorAll<HTMLInputElement>('input[name^="model"]').forEach((input) => {
      input.checked = input.value === model;
    });
  };
  const modelChoice = (name: string): HTMLElement =>
    radios(name, "Network", models.map((m) => ({ value: m, label: MODEL_NAMES[m] })), model, (value) => {
      model = value;
      refresh();
    });

  $("#tradeoff-body").replaceChildren(
    el(
      "div",
      { class: "controls" },
      modelChoice("model-tradeoff"),
      radios<Axis>("axis", "Cost", [{ value: "bytes", label: "Size" }, { value: "total_pj", label: "Estimated energy" }], axis, (value) => {
        axis = value;
        drawPlot(plot.clientWidth);
      }),
    ),
    baseline,
    plot,
    el(
      "ul",
      { class: "key", "aria-label": "Key" },
      keyItem("FP32", 32, 32, null),
      keyItem("8-bit weights, 8-bit activations", 8, 8, "per-channel"),
      keyItem("4-bit weights, 8-bit activations", 4, 8, "per-channel"),
      keyItem("4-bit weights and activations", 4, 4, "per-channel"),
      keyItem("Hollow: one scale per layer instead of per channel", 8, 8, "per-tensor"),
      el("li", {}, "QAT: retrained with rounding"),
    ),
    table,
  );
  $("#sensitivity-body").replaceChildren(el("div", { class: "controls" }, modelChoice("model-sensitivity")), naming, layers);
  refresh();
  onWidth(plot, drawPlot);
  onWidth(layers, drawLayers);

  $("#constants").replaceChildren(
    el(
      "div",
      { class: "scroll", tabindex: 0, role: "region", "aria-label": "Energy figures" },
      el(
        "table",
        {},
        el("thead", {}, el("tr", {}, ...["Operation", "Picojoules", "Source"].map((h) => el("th", { scope: "col" }, h)))),
        el(
          "tbody",
          {},
          ...Object.entries(constants).map(([name, c]) =>
            el("tr", {}, el("th", { scope: "row" }, name.replaceAll("_", " ")), el("td", {}, String(Number(c.pj.toPrecision(3)))), el("td", {}, c.source)),
          ),
        ),
      ),
    ),
  );
}
