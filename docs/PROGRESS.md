# Progress

Results live in the generated blocks of [README.md](../README.md), which come from `results/`. No figure is repeated here, so nothing here can go stale.

## Done
- Phase 0: package, lint, types, tests and web app. CI and the Pages site are live.
- Phase 1: data splits, three models, deterministic training with time caps and resume.
- Phase 2: quantizers, observers, BatchNorm folding, fake-quant, PTQ.
- Phase 3: integer-only NumPy engine with INT4 packing, checked against fake-quant.
- Phase 4: sweep, per-layer sensitivity, QAT, paired bootstrap, cost model.
- Phase 5 and 6: web lab with the four views plus a per-layer sensitivity chart. axe-core reports no violations at 390, 768 and 1440 px in light and at 390 and 1440 px in dark.
- Phase 7: one Python and one web review. Every defect they reported was fixed.

## In progress
- ResNet-20 and the depthwise model are being retrained with deterministic kernels, then swept.

## Known problems
- None open.
