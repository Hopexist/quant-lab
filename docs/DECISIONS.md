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
- Playwright's Chrome is not installed, so browser checks used the Playwright library with Edge, plus axe-core.
- `pr-review-toolkit` and `context7` are not installed. Two equivalent review agents were used, one for Python and one for the web.
- The browser engine ports conv and linear only, because the Fashion-MNIST model has no residual add or pooling.
- The first results were discarded: the same QAT seed gave different test accuracy on two runs. GPU kernels are now forced to be deterministic, and all models were trained and swept again.
- The git SHA in a result is captured when the process starts, so editing during a run cannot mislabel it.
- `cifar-dscnn` trains for 20 epochs and gets 3 QAT epochs, because depthwise layers are about three times slower on this GPU.
- ResNet-20 first failed the 99.5% agreement check, with as little as 94.6% at 4 bits. The cause was PyTorch's reduced-precision TF32 convs on the GPU, in the float simulation and not in the integer engine. TF32 is now off and every sweep was run again. The trained weights were kept.
