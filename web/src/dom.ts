export function $<T extends Element = HTMLElement>(selector: string, root: ParentNode = document): T {
  const found = root.querySelector<T>(selector);
  if (!found) throw new Error(`missing element ${selector}`);
  return found;
}

type Attrs = Record<string, string | number>;

function fill<T extends Element>(node: T, attrs: Attrs, children: (Node | string)[]): T {
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, String(value));
  node.append(...children);
  return node;
}

export const el = <K extends keyof HTMLElementTagNameMap>(
  tag: K,
  attrs: Attrs = {},
  ...children: (Node | string)[]
): HTMLElementTagNameMap[K] => fill(document.createElement(tag), attrs, children);

export const svg = <K extends keyof SVGElementTagNameMap>(
  tag: K,
  attrs: Attrs = {},
  ...children: (Node | string)[]
): SVGElementTagNameMap[K] =>
  fill(document.createElementNS("http://www.w3.org/2000/svg", tag), attrs, children);

/** A labelled radio group. Arrow keys work because these are native radios. */
export function radios<T extends string>(
  name: string,
  legend: string,
  options: { value: T; label: string }[],
  selected: T,
  onChange: (value: T) => void,
  hideLegend = false,
): HTMLFieldSetElement {
  const set = el("fieldset", { class: "choice" });
  set.append(el("legend", hideLegend ? { class: "sr" } : {}, legend));
  for (const { value, label } of options) {
    const input = el("input", { type: "radio", name, value });
    input.checked = value === selected;
    input.addEventListener("change", () => onChange(value));
    set.append(el("label", {}, input, el("span", {}, label)));
  }
  return set;
}

export const cssVar = (name: string): string =>
  getComputedStyle(document.documentElement).getPropertyValue(name).trim();

export const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");

/** Canvas sized to its CSS box in device pixels, with a context in CSS pixels. */
export function fitCanvas(canvas: HTMLCanvasElement): [CanvasRenderingContext2D, number, number] {
  const { width, height } = canvas.getBoundingClientRect();
  const ratio = devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("this browser cannot draw to a canvas");
  ctx.scale(ratio, ratio);
  return [ctx, width, height];
}

export function showError(host: Element, error: unknown, retry: () => void): void {
  const message = error instanceof Error ? error.message : String(error);
  const button = el("button", { type: "button" }, "Load again");
  button.addEventListener("click", () => {
    button.disabled = true;
    retry();
  });
  host.replaceChildren(el("p", { role: "alert", class: "error" }, `Data missing: ${message}. `, button));
}
