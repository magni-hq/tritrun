# Compressed weight transpose experiment

This standalone compilation probe instantiates one, two and four tiles.
It ends after the projection kernel and has no runtime entry point.
Use CUDA 12.8 from this directory to inspect resource use and the warp loads.
The first patch restores the dynamic four-tile probe reference. The second combines the transpose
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

Run `sh verify.sh` to reconstruct and hash all the probe sources.
The additional patches apply independently to `frag.cu`. Use the same
compilation flags above for any of these variants.

* `four` instantiates four tiles with two minimum resident blocks.
* `one` changes that minimum to one block.
* `lut` replaces digit extraction with shared table lookups.
* `packed` writes activation windows during quantization.
* `warp.cu` is a separate probe for warp synchronization during rotation.

For the fixed projection, run `python3 defer.py stock.cu > late.cu` after
creating the reference above. Compile it with the same flags. The probe
assumes full tiles and a fixed projection shape. It emits both tile counts
for ordinary decode (`std`) and transposed decode (`raw`). The corresponding
`ref` and `end` functions defer inverse RMS until after accumulation and
before the dependent launch trigger.
