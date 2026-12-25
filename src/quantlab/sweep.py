"""Run the experiment grid and write results/*.json.

python -m quantlab.sweep [--model cifar-resnet20]
"""

import argparse
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from quantlab import cost, data, qat, results
from quantlab.fakequant import FakeQuantNet, QuantConfig, make_config, quantize_ptq
from quantlab.fold import fold
from quantlab.intengine import lower
from quantlab.models import INPUT_SHAPE, SPECS, GraphNet, predict
from quantlab.observers import OBSERVERS
from quantlab.stats import paired_change
from quantlab.train import load_trained
from quantlab.verify import int_predictions, layer_errors

INT_CHECK_IMAGES = 500
LAYER_CHECK_IMAGES = 64
PRECISIONS = [(8, 8), (4, 8), (4, 4)]
QAT = {
    "fmnist-cnn": {"epochs": 8, "lr": 0.01, "pad": 0},
    "cifar-resnet20": {"epochs": 8, "lr": 0.01, "pad": 4},
    "cifar-dscnn": {"epochs": 3, "lr": 0.01, "pad": 4},
}


@dataclass
class Bench:
    model: str
    seed: int  # of the training run
    net: GraphNet  # folded float model
    train: data.Split
    calib: data.Split
    val: data.Split
    test: data.Split

    def correct(self, fn: Any, split: data.Split) -> np.ndarray:
        return (predict(fn, split.x).argmax(1) == split.y).cpu().numpy()


def load_bench(model: str) -> Bench:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train = data.load(model, "train", device)
    return Bench(
        model,
        results.read(f"train_{model}")["seed"], fold(load_trained(model, device)),
        train, train.take(data.CALIBRATION_SIZE),
        data.load(model, "val", device), data.load(model, "test", device),
    )  # fmt: skip


def energy(b: Bench, cfg: QuantConfig | None) -> dict[str, Any]:
    p = (
        cost.Precision(cfg.w_bits, cfg.a_bits, cfg.per_channel)
        if cfg
        else cost.Precision.fp32(b.net.ops)
    )
    return cost.estimate(b.net.ops, INPUT_SHAPE[b.model], p)


def common(b: Bench) -> dict[str, Any]:
    return {"model": b.model, "seed": b.seed, "calibration_count": len(b.calib)}


def choose_observers(b: Bench) -> dict[tuple[int, int], str]:
    """Best activation observer per precision, on validation, with per-channel weights."""
    rows, chosen = [], {}
    for w, a in PRECISIONS:
        scores = {}
        for name in OBSERVERS:
            fq = quantize_ptq(b.net, b.calib.x, make_config(b.net.ops, w, a, True, name))
            scores[name] = float(b.correct(fq, b.val).mean())
            rows.append({"w_bits": w, "a_bits": a, "observer": name, "val_accuracy": scores[name]})
        chosen[w, a] = max(scores, key=lambda k: scores[k])
    results.save(
        f"observers_{b.model}",
        {"kind": "observers", **common(b), "granularity": "per-channel", "n_samples": len(b.val),
         "split": "val", "rows": rows,
         "chosen": {f"w{w}a{a}": name for (w, a), name in chosen.items()}},
    )  # fmt: skip
    return chosen


def integer_check(b: Bench, fq: FakeQuantNet) -> dict[str, Any]:
    """Compare the integer engine with fake-quant on validation images."""
    n = LAYER_CHECK_IMAGES
    model, images = lower(fq, INPUT_SHAPE[b.model]), b.val.x[:INT_CHECK_IMAGES]
    fake = predict(fq, images).argmax(1).cpu().numpy()
    return {
        "n_images": len(images),
        "n_layer_images": n,
        "agreement": float((int_predictions(model, images) == fake).mean()),
        "max_layer_error_lsb": max(layer_errors(fq, model, images[:n].cpu().numpy()).values()),
    }


def evaluate(b: Bench, fq: FakeQuantNet, w: int, a: int, method: str, edges8: bool, **extra: Any):
    cfg, base = fq.cfg, b.correct(b.net, b.test)
    new = b.correct(fq, b.test)
    grain = "per-channel" if cfg.per_channel else "per-tensor"
    name = f"{b.model}_w{w}a{a}_{grain}_{method}" + ("_edges8" if edges8 else "")
    change = paired_change(base, new)
    check = integer_check(b, fq)
    results.save(
        name,
        {"kind": "quantized", **common(b), "w_bits": w, "a_bits": a, "granularity": grain,
         "observer": cfg.observer, "method": method, "first_last_8bit": edges8, "split": "test",
         "n_samples": len(b.test), "accuracy": float(new.mean()),
         "fp32_accuracy": float(base.mean()), **change, "integer_engine": check,
         **extra, "cost": energy(b, cfg)},
    )  # fmt: skip
    print(f"{name}: {new.mean():.4f} ({change['change']:+.4f}, {change['verdict']}) {check}")


def sensitivity(b: Bench, observer: str) -> None:
    """Weights of one layer at 4 bits, everything else at 8, on validation."""
    ops = b.net.ops
    base_cfg = make_config(ops, 8, 8, True, observer)
    fq = quantize_ptq(b.net, b.calib.x, base_cfg)
    base, rows = b.correct(fq, b.val), []
    for layer in base_cfg.w_bits:
        cfg = QuantConfig({**base_cfg.w_bits, layer: 4}, base_cfg.a_bits, True, observer)
        ok = b.correct(FakeQuantNet(b.net, cfg, fq.act_q), b.val)
        rows.append({"layer": layer, "accuracy": float(ok.mean()), **paired_change(base, ok)})
    results.save(
        f"sensitivity_{b.model}",
        {"kind": "sensitivity", **common(b), "granularity": "per-channel", "observer": observer,
         "w_bits": "one layer at 4, the rest at 8", "a_bits": 8, "split": "val",
         "n_samples": len(b.val), "w8a8_accuracy": float(base.mean()), "rows": rows},
    )  # fmt: skip


def sweep(model: str) -> None:
    b = load_bench(model)
    fp32 = b.correct(b.net, b.test)
    trained = results.read(f"train_{model}")
    results.save(
        f"{model}_fp32",
        {"kind": "fp32", **common(b), "w_bits": 32, "a_bits": 32, "granularity": None,
         "observer": None, "method": "float", "split": "test", "n_samples": len(b.test),
         "accuracy": float(fp32.mean()), "epochs_reached": trained["epochs_reached"],
         "epochs_planned": trained["epochs_planned"], "cost": energy(b, None)},
    )  # fmt: skip
    print(f"{model} fp32: {fp32.mean():.4f}")
    chosen = choose_observers(b)
    print("observers", chosen)
    sensitivity(b, chosen[8, 8])
    for w, a in PRECISIONS:
        for per_channel in (True, False):
            for edges8 in (False, True) if w == 4 else (False,):
                cfg = make_config(b.net.ops, w, a, per_channel, chosen[w, a], edges8)
                evaluate(b, quantize_ptq(b.net, b.calib.x, cfg), w, a, "ptq", edges8)
        if w == 4:
            cfg = make_config(b.net.ops, w, a, True, chosen[w, a])
            start = quantize_ptq(b.net, b.calib.x, cfg)
            settings = QAT[model]
            tuned, history = qat.qat(start, b.train, b.val, seed=b.seed, **settings)
            evaluate(b, tuned, w, a, "qat", False, qat=settings, qat_val_history=history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(SPECS), action="append")
    for name in parser.parse_args().model or list(SPECS):
        sweep(name)
