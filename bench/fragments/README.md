# Compressed weight transpose experiment

This standalone compilation probe instantiates one, two and four tiles.
It ends after the projection kernel and has no runtime entry point.
Use CUDA 12.8 from this directory to inspect resource use and the warp loads.
The first patch restores the reference. The second combines the transpose
with packed activations and a different occupancy target.

```sh
patch -o stock.cu frag.cu < stock.patch
patch -o combo.cu frag.cu < combo.patch
for variant in stock frag combo; do
  for arch in 90 100; do
    nvcc -O3 --use_fast_math -std=c++17 -arch=sm_$arch -I../../src -cubin "$variant.cu" -o "$variant$arch.cubin" -Xptxas=-v
    cuobjdump --dump-sass "$variant$arch.cubin" > "$variant$arch.sass"
  done
done
```

Generated instruction counts do not establish speed or output parity.
