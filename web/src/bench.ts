import { $, el, radios, showError } from "./dom";
import { type Bits, type Model, totals, weightCount } from "./engine";
import { kb, pct, uj } from "./format";
import type { Reply, Request } from "./worker";

export function startBench(model: Model): void {
  const bits: Bits[] = model.layers.map(() => 8);
  const host = $("#bench-body");
  let id = 0;

  const accuracy = el("strong", {}, "…");
  const compare = el("p");
  const status = el("p", { class: "sr", role: "status" });
  const bar = el("progress", { max: model.subset, value: 0, "aria-label": "Images classified" });
  const size = el("dd");
  const energy = el("dd");
  const cells: { bytes: HTMLElement; energy: HTMLElement }[] = [];

  const worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
  worker.onmessage = ({ data }: MessageEvent<Reply>) => {
    if (data.type === "error") return fail(data.message);
    if (data.id !== id) return;
    if (data.type === "progress") bar.value = data.done;
    else showResult(data.correct, data.ms);
  };
  worker.onerror = (e) => fail(e.message || "the background worker did not start");

  function fail(message: string): void {
    worker.terminate();
    showError(host, message, () => startBench(model));
  }

  function showResult(correct: number, ms: number): void {
    const base = Math.round(model.fp32.accuracy * model.subset);
    const gap = correct - base;
    const versus = gap === 0 ? "the same as FP32" : `${Math.abs(gap)} ${gap < 0 ? "fewer" : "more"} than FP32`;
    accuracy.textContent = pct(correct / model.subset);
    accuracy.classList.remove("busy");
    compare.textContent = `${correct} of ${model.subset} images right, ${versus}. Took ${(ms / 1000).toFixed(1)} s in your browser.`;
    bar.classList.add("idle");
    status.textContent = `Accuracy ${pct(correct / model.subset)}, ${versus}`;
  }

  function update(): void {
    id++;
    accuracy.classList.add("busy");
    bar.value = 0;
    bar.classList.remove("idle");
    const t = totals(model, bits);
    const share = (part: number, whole: number): string => `${((100 * part) / whole).toFixed(0)}% of FP32`;
    size.textContent = `${kb(t.bytes)}, ${share(t.bytes, model.fp32.bytes)}`;
    energy.textContent = `${uj(t.energyPj)}, ${share(t.energyPj, model.fp32.energyPj)}`;
    model.layers.forEach((layer, i) => {
      const c = layer.variants[bits[i]].cost;
      cells[i].bytes.textContent = kb(c.bytes);
      cells[i].energy.textContent = uj(c.compute_pj + c.sram_pj + c.dram_pj);
    });
    worker.postMessage({ id, bits } satisfies Request);
  }

  const rows = model.layers.map((layer, i) => {
    const cell = { bytes: el("td"), energy: el("td") };
    cells.push(cell);
    const choice = radios(
      `bits-${layer.name}`,
      `Bits for ${layer.name}`,
      [
        { value: "8", label: "8" },
        { value: "4", label: "4" },
      ],
      "8",
      (value) => {
        bits[i] = Number(value) as Bits;
        update();
      },
      true,
    );
    return el(
      "tr",
      {},
      el("th", { scope: "row" }, layer.name),
      el("td", {}, weightCount(layer).toLocaleString("en")),
      el("td", {}, choice),
      cell.bytes,
      cell.energy,
    );
  });

  const setAll = (value: Bits): void => {
    bits.fill(value);
    host.querySelectorAll<HTMLInputElement>("table input").forEach((input) => {
      input.checked = input.value === String(value);
    });
    update();
  };
  const presets = ([8, 4] as const).map((value) => {
    const button = el("button", { type: "button" }, `Set all to ${value} bits`);
    button.addEventListener("click", () => setAll(value));
    return button;
  });

  const heads = ["Layer", "Weights", "Bits", "Size", "Estimated energy"];
  const table = el(
    "table",
    {},
    el("caption", { class: "sr" }, "Weight bits, size and estimated energy for each layer"),
    el("thead", {}, el("tr", {}, ...heads.map((h) => el("th", { scope: "col" }, h)))),
    el("tbody", {}, ...rows),
  );
  host.replaceChildren(
    el(
      "div",
      { class: "bench" },
      el("div", {}, table, el("div", { class: "presets" }, ...presets)),
      el(
        "div",
        { class: "result" },
        accuracy,
        compare,
        bar,
        status,
        el(
          "dl",
          { class: "readout", style: "background:none" },
          el("div", {}, el("dt", {}, "Model size"), size),
          el("div", {}, el("dt", {}, "Estimated energy per image"), energy),
        ),
      ),
    ),
    el(
      "p",
      { class: "note" },
      `One image is ${pct(1 / model.subset)} of this ${model.subset}-image set, so small gaps here are noise. Activations stay at 8 bits. Energy for 4-bit layers is extrapolated.`,
    ),
  );
  update();
}
