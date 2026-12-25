# Decisions

One line each, newest last.

- `setup.sh` was carried out step by step instead of run, because it stops when the `claude` command is not on PATH. Plugins already present in the session were used.
- `.gitignore` uses `/data/`, not `data/`, so `web/public/data/` is committed.
- PyTorch comes from the CUDA index on Windows and the CPU index on Linux, to keep CI small.
- Datasets are held as tensors on the GPU and augmented there. There are no DataLoader workers.
- Images are fed as pixel / 255 with no mean or std. The integer engine then reads raw pixels (scale 1/255, zero-point 0) and BatchNorm absorbs the offset.
- Models are a flat op list shared by training, folding, fake-quant, the integer engine, cost and export.
- `cifar-resnet20` uses 1x1 conv shortcuts (option B), so a shortcut is an ordinary conv layer.
- `fmnist-cnn` downsamples in its first conv to keep browser inference near 1.9M MACs per image.
