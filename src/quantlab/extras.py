"""Follow-up experiments: greedy mixed precision, QAT seed spread, array sizes.

python -m quantlab.extras [--model cifar-resnet20]
"""

import argparse
from dataclasses import replace

import numpy as np

from quantlab import cost, qat, results
from quantlab.fakequant import FakeQuantNet, make_config, quantize_ptq
from quantlab.models import INPUT_SHAPE, SPECS
from quantlab.stats import paired_change
from quantlab.sweep import QAT, Bench, common, energy, integer_check, load_bench

MAX_VAL_LOSS = 0.005  # largest validation drop below W8A8 the chosen mix may have
QAT_SEEDS = (0, 1, 2)
ARRAYS = (16, 32, 64)


def with_layer_at_4(fq: FakeQuantNet, layer: str) -> FakeQuantNet:
    cfg = replace(fq.cfg, w_bits={**fq.cfg.w_bits, layer: 4})
    return FakeQuantNet(fq.net, cfg, fq.act_q)


def greedy_mix(b: Bench) -> None:
    """Move one layer at a time to 4 bits: most estimated energy saved per point lost."""
    observer = results.read(f"observers_{b.model}")["chosen"]["w8a8"]
    fq = quantize_ptq(b.net, b.calib.x, make_config(b.net.ops, 8, 8, True, observer))
    start = acc = float(b.correct(fq, b.val).mean())
    joules = energy(b, fq.cfg)["total_pj"]
    path, chosen = [], fq
    while left := [name for name, bits in fq.cfg.w_bits.items() if bits == 8]:
        options = []
        for name in left:
            trial = with_layer_at_4(fq, name)
            trial_acc = float(b.correct(trial, b.val).mean())
            trial_pj = energy(b, trial.cfg)["total_pj"]
            # One validation image is the smallest loss that counts, so a free win cannot
            # divide by zero.
            lost = max(acc - trial_acc, 1 / len(b.val))
            options.append(((joules - trial_pj) / lost, name, trial, trial_acc, trial_pj))
        _, name, fq, acc, joules = max(options, key=lambda o: o[0])
        path.append({"layer": name, "val_accuracy": acc, "total_pj": joules})
        if start - acc <= MAX_VAL_LOSS:
            chosen = fq
    base, new = b.correct(b.net, b.test), b.correct(chosen, b.test)
    results.save(
        f"mixed_{b.model}",
        {"kind": "mixed", **common(b), "w_bits": chosen.cfg.w_bits, "a_bits": 8,
         "granularity": "per-channel", "observer": observer, "w8a8_val_accuracy": start,
         "max_val_loss": MAX_VAL_LOSS, "n_val": len(b.val), "path": path, "split": "test",
         "n_samples": len(b.test), "accuracy": float(new.mean()),
         "fp32_accuracy": float(base.mean()), **paired_change(base, new),
         "integer_engine": integer_check(b, chosen), "cost": energy(b, chosen.cfg)},
    )  # fmt: skip
    print(f"{b.model} mixed: {new.mean():.4f} {chosen.cfg.w_bits}")


def qat_seeds(b: Bench) -> None:
    """Repeat W4A4 per-channel QAT from the same float model with different seeds."""
    observer = results.read(f"observers_{b.model}")["chosen"]["w4a4"]
    cfg = make_config(b.net.ops, 4, 4, True, observer)
    ptq = quantize_ptq(b.net, b.calib.x, cfg)
    scores = []
    for seed in QAT_SEEDS:
        tuned, _ = qat.qat(ptq, b.train, b.val, seed=seed, **QAT[b.model])
        scores.append(float(b.correct(tuned, b.test).mean()))
    results.save(
        f"qat_seeds_{b.model}",
        {"kind": "qat-seeds", **common(b), "seeds": QAT_SEEDS, "w_bits": 4, "a_bits": 4,
         "granularity": "per-channel", "observer": observer, "split": "test",
         "n_samples": len(b.test), "accuracies": scores, "mean": float(np.mean(scores)),
         "std": float(np.std(scores, ddof=1)), "qat": QAT[b.model]},
    )  # fmt: skip
    print(f"{b.model} qat seeds: {scores}")


def array_sizes(b: Bench) -> None:
    """Estimated cycles and energy of W8A8 on larger systolic arrays."""
    cfg = make_config(b.net.ops, 8, 8, True, "minmax")
    p = cost.Precision(cfg.w_bits, cfg.a_bits, True)
    rows = []
    for n in ARRAYS:
        est = cost.estimate(b.net.ops, INPUT_SHAPE[b.model], p, n)
        used = est["macs"] / (est["cycles"] * n * n)
        keys = ("cycles", "compute_pj", "sram_pj", "dram_pj", "total_pj")
        rows.append({"array": n, "utilisation": used, **{k: est[k] for k in keys}})
    results.save(
        f"arrays_{b.model}",
        {"kind": "arrays", **common(b), "w_bits": 8, "a_bits": 8, "granularity": "per-channel",
         "label": "estimated", "rows": rows},
    )  # fmt: skip


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(SPECS), action="append")
    for model in parser.parse_args().model or list(SPECS):
        bench = load_bench(model)
        array_sizes(bench)
        greedy_mix(bench)
        qat_seeds(bench)
