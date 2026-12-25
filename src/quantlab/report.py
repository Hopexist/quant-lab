"""Fill the README's generated blocks and draw its chart from results/*.json."""

import re
from typing import Any

from quantlab import results

README = results.ROOT / "README.md"
CHART = results.ROOT / "docs" / "accuracy-change.svg"
MODELS = {"cifar-resnet20": "CIFAR-10 ResNet-20", "fmnist-cnn": "Fashion-MNIST CNN"}


def runs(model: str) -> list[dict[str, Any]]:
    """Quantized runs from most to least bits, best accuracy first within a precision."""
    found = [results.read(p.stem) for p in results.RESULTS.glob(f"{model}_w*.json")]
    return sorted(found, key=lambda r: (-r["w_bits"], -r["a_bits"], -r["accuracy"], r["name"]))


def label(r: dict[str, Any]) -> str:
    edges = ", ends at 8" if r["first_last_8bit"] else ""
    return f"W{r['w_bits']}A{r['a_bits']} {r['granularity']} {r['method'].upper()}{edges}"


def table(model: str) -> str:
    fp32 = results.read(f"{model}_fp32")
    lines = [
        "| Run | Test accuracy | Change, points (95% interval) | Verdict | Size, kB "
        "| Est. compute, µJ | Est. SRAM, µJ | Est. DRAM, µJ |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in [fp32, *runs(model)]:
        c, change, verdict = r["cost"], "", "baseline"
        if r is not fp32:
            low, high = (100 * v for v in r["ci95"])
            change, verdict = f"{100 * r['change']:+.2f} ({low:+.2f} to {high:+.2f})", r["verdict"]
        energy = " | ".join(f"{c[k] / 1e6:.2f}" for k in ("compute_pj", "sram_pj", "dram_pj"))
        name = "FP32" if r is fp32 else label(r)
        lines.append(
            f"| {name} | {100 * r['accuracy']:.2f}% | {change} | {verdict} "
            f"| {c['bytes'] / 1000:.1f} | {energy} |"
        )
    return "\n".join(lines)


def training(model: str) -> str:
    t, fp32 = results.read(f"train_{model}"), results.read(f"{model}_fp32")
    return (
        f"- {MODELS[model]}: {t['params']:,} parameters, {t['epochs_reached']} of "
        f"{t['epochs_planned']} planned epochs, seed {t['seed']}. FP32 reaches "
        f"{100 * fp32['accuracy']:.2f}% on {fp32['n_samples']:,} test images."
    )


def layers(model: str) -> str:
    s = results.read(f"sensitivity_{model}")
    lower = sorted((r for r in s["rows"] if r["verdict"] == "lower"), key=lambda r: r["change"])
    named = ", ".join(f"`{r['layer']}` ({100 * r['change']:+.2f})" for r in lower) or "none"
    return (
        f"- {MODELS[model]}: {len(lower)} of {len(s['rows'])} layers lose measurable validation "
        f"accuracy when only their weights go to 4 bits: {named}."
    )


def engine(model: str) -> str:
    checks = [r["integer_engine"] for r in runs(model)]
    return (
        f"- {MODELS[model]}: predictions agree on {100 * min(c['agreement'] for c in checks):.1f}% "
        f"or more of {checks[0]['n_images']} images in all {len(checks)} runs, and no layer is off "
        f"by more than {max(c['max_layer_error_lsb'] for c in checks)} LSB on "
        f"{checks[0]['n_layer_images']} images."
    )


def chart() -> str:
    """Accuracy change with its interval for every run, as a dot plot."""
    rows = [(m, r) for m in MODELS for r in runs(m)]
    low = min(100 * r["ci95"][0] for _, r in rows)
    high = max(max(100 * r["ci95"][1] for _, r in rows), 0.5)
    left, width, step = 300, 860, 24

    def x(v: float) -> float:
        return left + (v - low) / (high - low) * (width - left - 30)

    body, y = [], 20
    tick = next(t for t in (0.5, 1, 2, 5, 10, 20) if (high - low) / t <= 8)
    ticks = [i * tick for i in range(int(low / tick), int(high / tick) + 1)]
    for model, name in MODELS.items():
        y += 14
        body.append(f'<text x="12" y="{y}" font-weight="700">{name}</text>')
        for r in runs(model):
            y += step
            a, b, c = (x(100 * v) for v in (*r["ci95"], r["change"]))
            clear = r["verdict"] != "no measurable change"
            fill, line = ("#b3202c", "#b3202c") if clear else ("#f8fbf8", "#10271d")
            body.append(
                f'<text x="{left - 14}" y="{y + 5}" text-anchor="end">{label(r)}</text>'
                f'<path d="M{a:.1f} {y}H{b:.1f}" stroke="{line}" stroke-width="2"/>'
                f'<circle cx="{c:.1f}" cy="{y}" r="5" fill="{fill}" stroke="{line}" '
                'stroke-width="2"/>'
            )
        y += step
    grid = "".join(
        f'<path d="M{x(t):.1f} 16V{y}" stroke="{"#10271d" if t == 0 else "#c3d9c9"}"/>'
        f'<text x="{x(t):.1f}" y="{y + 18}" text-anchor="middle">{t:g}</text>'
        for t in ticks
    )
    note = "Test accuracy change against FP32, percentage points. Hollow: no measurable change."
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {y + 52}" '
        f'font-family="sans-serif" font-size="14" fill="#10271d" role="img" aria-label="{note}">'
        f'<rect width="100%" height="100%" fill="#f8fbf8"/>{grid}{"".join(body)}'
        f'<text x="{width - 30}" y="{y + 42}" text-anchor="end">{note}</text></svg>\n'
    )


def render(readme: str) -> str:
    """Replace everything between <!-- name --> and <!-- /name --> markers."""
    blocks = {f"table-{m}": table(m) for m in MODELS}
    for name, fn in (("training", training), ("layers", layers), ("engine", engine)):
        blocks[name] = "\n".join(fn(m) for m in MODELS)
    for name, text in blocks.items():
        pattern = rf"(<!-- {name} -->\n).*?(<!-- /{name} -->)"
        readme, count = re.subn(
            pattern, lambda m, t=text: m[1] + t + "\n" + m[2], readme, flags=re.S
        )
        if count != 1:
            raise ValueError(f"README needs exactly one {name} block")
    return readme


if __name__ == "__main__":
    README.write_text(render(README.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
    CHART.write_text(chart(), encoding="utf-8", newline="\n")
