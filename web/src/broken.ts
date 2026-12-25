import type { Broken } from "./data";
import { $, el } from "./dom";
import { argmax } from "./engine";
import { pct } from "./format";

const SIDE = 28;

function picture(b64: string, label: string): HTMLCanvasElement {
  const canvas = el("canvas", { width: SIDE, height: SIDE, role: "img", "aria-label": label });
  const pixels = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
  const image = new ImageData(SIDE, SIDE);
  pixels.forEach((v, i) => image.data.set([v, v, v, 255], 4 * i));
  canvas.getContext("2d")?.putImageData(image, 0, 0);
  return canvas;
}

const score = (value: number, kind: string): HTMLElement =>
  el(
    "td",
    {},
    el("div", { class: `score ${kind}` }, el("i", { style: `width:${100 * value}%` }), el("span", {}, pct(value))),
  );

export function startBroken(data: Broken, classes: string[]): void {
  const host = $("#broken-body");
  const summary = el(
    "p",
    { class: "note" },
    `On ${data.nSamples.toLocaleString("en")} validation images, INT4 weights and activations lost ${data.broken} that FP32 gets right and gained ${data.fixed} that FP32 gets wrong.`,
  );
  if (data.items.length === 0) {
    host.replaceChildren(summary);
    return;
  }
  const stage = el("div", { class: "case" });
  const verdict = el("p", { class: "note", "aria-live": "polite" });
  const buttons = data.items.map((item, i) => {
    const button = el("button", { type: "button" }, picture(item.image, `${classes[item.label]}, example ${i + 1}`));
    button.addEventListener("click", () => select(i));
    return button;
  });

  function select(index: number): void {
    buttons.forEach((b, i) => b.setAttribute("aria-pressed", String(i === index)));
    const item = data.items[index];
    const guess = classes[argmax(item.int4, 0, classes.length)];
    const truth = classes[item.label];
    const rows = classes.map((name, c) =>
      el("tr", {}, el("th", { scope: "row" }, name), score(item.fp32[c], "fp32"), score(item.int4[c], "int4")),
    );
    verdict.textContent = `This is labelled ${truth}. INT4 calls it ${guess}.`;
    stage.replaceChildren(
      el("div", {}, picture(item.image, truth)),
      el(
        "div",
        {},
        el(
          "table",
          {},
          el("caption", { class: "sr" }, "Class scores"),
          el("thead", {}, el("tr", {}, ...["Class", "FP32 score", "INT4 score"].map((h) => el("th", { scope: "col" }, h)))),
          el("tbody", {}, ...rows),
        ),
      ),
    );
  }

  host.replaceChildren(
    summary,
    el("p", { class: "note" }, `Pick one of the first ${data.items.length} it lost.`),
    el("div", { class: "thumbs" }, ...buttons),
    verdict,
    stage,
  );
  select(0);
}
