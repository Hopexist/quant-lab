"""Write the web lab's data: packed weights, a fixed image subset, golden vectors, results."""

import base64
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from quantlab import cost, results
from quantlab.data import FMNIST_CLASSES
from quantlab.fakequant import FakeQuantNet, QuantConfig, make_config, quantize_ptq
from quantlab.intengine import IntOp, logits, lower, run
from quantlab.models import INPUT_SHAPE, SPECS, predict, shapes
from quantlab.quant import dequantize, pack_int4
from quantlab.sweep import Bench, load_bench

MODEL = "fmnist-cnn"
OUT = results.ROOT / "web" / "public" / "data"
GOLDEN = results.ROOT / "web" / "test" / "golden.json"
SUBSET = 500
GOLDEN_BITS = [[8, 8, 8, 8], [4, 4, 4, 4], [8, 4, 4, 8], [4, 8, 8, 4]]
BROKEN_SHOWN = 12


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")


def b64(x: np.ndarray) -> str:
    return base64.b64encode(x.tobytes()).decode()


def with_bits(fq: FakeQuantNet, bits: list[int]) -> FakeQuantNet:
    """The same model and activation grids with other weight bits per layer."""
    w_bits = dict(zip(fq.cfg.w_bits, bits, strict=True))
    cfg = QuantConfig(w_bits, fq.cfg.a_bits, fq.cfg.per_channel, fq.cfg.observer)
    return FakeQuantNet(fq.net, cfg, fq.act_q)


def variant(layer: IntOp, est: dict[str, Any], blob: bytearray) -> dict[str, Any]:
    assert layer.weight is not None and layer.bias is not None
    packed = pack_int4(layer.weight) if layer.w_bits == 4 else layer.weight
    offset = len(blob)
    blob.extend(packed.tobytes())
    return {
        "offset": offset, "length": packed.nbytes, "bias": layer.bias.tolist(),
        "mult": layer.mult.tolist(), "shift": layer.shift.tolist(),
        "cost": est["layers"][layer.op.name],
    }  # fmt: skip


def export_model(b: Bench, fq: FakeQuantNet) -> None:
    """Both weight widths of every layer, so the browser can mix them freely."""
    ops, shape, blob = b.net.ops, INPUT_SHAPE[MODEL], bytearray()
    size, layers = shapes(ops, shape), []
    lowered, estimates = {}, {}
    for bits in (8, 4):
        q = with_bits(fq, [bits] * len(ops))
        lowered[bits] = lower(q, shape)
        p = cost.Precision(q.cfg.w_bits, q.cfg.a_bits, True)
        estimates[bits] = cost.estimate(ops, shape, p)
    for i, op in enumerate(ops):
        layer = lowered[8].ops[i]
        layers.append({
            "name": op.name, "kind": op.kind, "cin": op.cin, "cout": op.cout, "k": op.k,
            "stride": op.stride, "in": size[op.inputs[0]], "out": size[op.name],
            "zpIn": layer.zp_in[0], "zpOut": layer.zp_out, "qmax": layer.qmax,
            "variants": {str(w): variant(lowered[w].ops[i], estimates[w], blob) for w in (8, 4)},
        })  # fmt: skip
    subset = b.val.take(SUBSET)
    fp32 = b.correct(b.net, subset)
    results.save(
        f"subset_{MODEL}",
        {"kind": "browser-subset", "w_bits": "4 or 8 per layer", "a_bits": 8,
         "granularity": "per-channel", "model": MODEL, "split": "val", "n_samples": SUBSET,
         "fp32_accuracy": float(fp32.mean()), "observer": fq.cfg.observer,
         "calibration_count": len(b.calib), "seed": b.seed},
    )  # fmt: skip
    fp32_cost = cost.estimate(ops, shape, cost.Precision.fp32(ops))
    write_json(OUT / "model.json", {
        "layers": layers, "classes": FMNIST_CLASSES, "subset": SUBSET,
        "inputDramPj": float(np.prod(shape)) / 4 * cost.PJ["dram_32b_read"],
        "fp32": {"accuracy": float(fp32.mean()), "bytes": fp32_cost["bytes"],
                 "energyPj": fp32_cost["total_pj"]},
    })  # fmt: skip
    (OUT / "weights.bin").write_bytes(bytes(blob))
    images = subset.x.cpu().numpy()
    (OUT / "images.bin").write_bytes(images.tobytes())
    (OUT / "labels.bin").write_bytes(subset.y.cpu().numpy().astype(np.uint8).tobytes())
    floats = [fq.params(op)[0].detach().cpu().numpy().ravel() for op in ops]
    (OUT / "float_weights.bin").write_bytes(np.concatenate(floats).astype("<f4").tobytes())


def export_golden(fq: FakeQuantNet, images: np.ndarray) -> None:
    cases = []
    for bits in GOLDEN_BITS:
        model = lower(with_bits(fq, bits), INPUT_SHAPE[MODEL])
        acts = run(model, images[:2])
        cases.append({
            "bits": bits, "logits": b64(logits(model, images)),
            "activations": {k: b64(v) for k, v in acts.items() if k != "input"},
        })  # fmt: skip
    write_json(GOLDEN, cases)


def softmax(x: Tensor) -> list[list[float]]:
    return [[round(v, 4) for v in row] for row in torch.softmax(x, 1).tolist()]


def export_broken(b: Bench) -> None:
    """Validation images FP32 gets right and INT4 gets wrong."""
    name = f"{MODEL}_w4a4_per-channel_ptq"
    observer = results.read(name)["observer"]
    cfg = make_config(b.net.ops, 4, 4, True, observer)
    fq = quantize_ptq(b.net, b.calib.x, cfg)
    fp32, y = predict(b.net, b.val.x), b.val.y
    model = lower(fq, INPUT_SHAPE[MODEL])
    q = np.concatenate([logits(model, c.cpu().numpy()) for c in b.val.x.split(500)])
    int4 = dequantize(torch.from_numpy(q).float(), fq.act_q[b.net.ops[-1].name]).to(y.device)
    broke = ((fp32.argmax(1) == y) & (int4.argmax(1) != y)).nonzero().flatten()
    fixed = int(((fp32.argmax(1) != y) & (int4.argmax(1) == y)).sum())
    show = broke[:BROKEN_SHOWN]
    results.save(
        f"broken_{MODEL}",
        {"kind": "broken", "w_bits": 4, "a_bits": 4,
         "granularity": "per-channel", "model": MODEL, "run": name, "split": "val",
         "n_samples": len(y),
         "broken": len(broke), "fixed": fixed, "observer": observer, "seed": b.seed,
         "calibration_count": len(b.calib)},
    )  # fmt: skip
    write_json(OUT / "broken.json", {
        "nSamples": len(y), "broken": len(broke), "fixed": fixed,
        "items": [
            {"image": b64(b.val.x[i].cpu().numpy()), "label": int(y[i]), "fp32": f, "int4": g}
            for i, f, g in zip(show, softmax(fp32[show]), softmax(int4[show]), strict=True)
        ],
    })  # fmt: skip


def slim(r: dict[str, Any]) -> dict[str, Any]:
    keys = ("name", "model", "method", "w_bits", "a_bits", "granularity", "first_last_8bit",
            "accuracy", "change", "ci95", "verdict", "n_samples", "epochs_reached")  # fmt: skip
    c = r["cost"]
    parts = {k: c[k] for k in ("bytes", "compute_pj", "sram_pj", "dram_pj", "total_pj",
                               "peak_activation_bytes", "extrapolated")}  # fmt: skip
    return {k: r[k] for k in keys if k in r} | parts


def export_runs() -> None:
    files = [results.read(p.stem) for p in sorted(results.RESULTS.glob("*.json"))]
    write_json(OUT / "runs.json", {
        "runs": [slim(r) for r in files if r["kind"] in ("fp32", "quantized")],
        "sensitivity": {r["model"]: r["rows"] for r in files if r["kind"] == "sensitivity"},
        "constants": cost.ENERGY_PJ,
            "counts": {
                "test": results.read(f"{MODEL}_fp32")["n_samples"],
                "val": results.read(f"sensitivity_{MODEL}")["n_samples"],
            },
    })  # fmt: skip


def main() -> None:
    b = load_bench(MODEL)
    observer = results.read(f"observers_{MODEL}")["chosen"]["w8a8"]
    fq = quantize_ptq(b.net, b.calib.x, make_config(SPECS[MODEL](), 8, 8, True, observer))
    export_model(b, fq)
    export_golden(fq, b.val.x[:SUBSET].cpu().numpy())
    export_broken(b)
    export_runs()
    print({p.name: p.stat().st_size for p in sorted(OUT.iterdir())}, GOLDEN.stat().st_size)


if __name__ == "__main__":
    main()
