"""Are the fp16 group scales of the PTQ1_0 file redundant?  Per tensor: distinct scales, distinct scales per row, rows whose groups
all share one scale, and the empirical entropy of the scales (bits per group), i.e. how many of the 2 scale bytes per 28-byte block
a lossless layout could drop.  Runs on any machine with the GGUF (CPU only):  python bench/scale_stats.py /w/<file>.gguf"""
import struct, sys
import numpy as np

def header(path):
    b = open(path, "rb").read(64 << 20)
    o = 4
    def rd(fmt):
        nonlocal o
        v = struct.unpack_from("<" + fmt, b, o); o += struct.calcsize("<" + fmt); return v[0]
    def rs():
        nonlocal o
        n = rd("Q"); s = b[o:o + n].decode("utf8", "replace"); o += n; return s
    T = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    def rv(t):
        if t == 8: return rs()
        if t == 9:
            et = rd("I"); n = rd("Q"); return [rv(et) for _ in range(n)]
        return rd(T[t])
    rd("I"); nt = rd("Q"); nk = rd("Q")
    meta = {}
    for _ in range(nk):
        k = rs(); t = rd("I"); meta[k] = rv(t)
    infos = []
    for _ in range(nt):
        n = rs(); nd = rd("I"); d = [rd("Q") for _ in range(nd)]; ty = rd("I"); off = rd("Q"); infos.append((n, d, ty, off))
    al = meta.get("general.alignment", 32)
    return infos, (o + al - 1) // al * al

def entropy(v):
    _, c = np.unique(v, return_counts=True); p = c / c.sum(); return float(-(p * np.log2(p)).sum())

path = sys.argv[1]
infos, data = header(path)
# PTQ1_0 tensors: 28 bytes per 128 weights
mm = np.memmap(path, dtype=np.uint8, mode="r")
ptq = [ty for n, d, ty, off in infos if n == "blk.0.ffn_gate.weight"][0]       # the fork-private PTQ1_0 type id
tot_groups = 0; tot_bits = {"global": 0.0, "row": 0.0}
agg = {}
for n, d, ty, off in infos:
    if len(d) != 2 or d[0] % 128 or ty != ptq: continue
    cols, rows = d; G = cols // 128
    nb = rows * G
    end = data + off + nb * 28
    if end > mm.size: continue
    blk = mm[data + off: end].reshape(rows, G, 28)
    sc = np.ascontiguousarray(blk[:, :, 26:28]).view("<u2").reshape(rows, G)
    uniq = np.unique(sc).size
    per_row = np.array([np.unique(r).size for r in sc[: min(rows, 4096)]])
    const_rows = float((per_row == 1).mean())
    h = entropy(sc.ravel())
    # bits if each row stored its own small table: log2(distinct in row) per group + the table
    row_bits = float(np.mean(np.log2(np.maximum(per_row, 1)))) + float(np.mean(per_row)) * 16 / G
    kind = n.split(".")[-2] if n.startswith("blk.") else n
    a = agg.setdefault(kind, [0, 0.0, 0.0, 0, 0.0])
    a[0] += nb; a[1] += h * nb; a[2] += row_bits * nb; a[3] = max(a[3], uniq); a[4] += const_rows * nb
    tot_groups += nb; tot_bits["global"] += h * nb; tot_bits["row"] += row_bits * nb
    if n.startswith(("blk.0.", "blk.3.", "output")):
        f = sc.view(np.float16).astype(np.float32)
        print(f"{n:34s} {rows:6d} x {G:3d} groups  distinct scales {uniq:6d}  per row: mean {per_row.mean():5.1f} max {per_row.max():3d}"
              f"  rows with one scale {100 * const_rows:5.1f}%  entropy {h:5.2f} bit  |s| {np.abs(f).mean():.4g} (min {np.abs(f).min():.3g} max {np.abs(f).max():.3g})", flush=True)
print("\nper tensor kind (all layers): groups, mean scale entropy (bit / group), per-row-table bits / group, max distinct, rows with one scale")
for k, a in sorted(agg.items(), key=lambda kv: -kv[1][0]):
    print(f"  {k:22s} {a[0]:11d}  {a[1] / a[0]:5.2f}  {a[2] / a[0]:5.2f}  {a[3]:6d}  {100 * a[4] / a[0]:5.1f}%")
print(f"\nall PTQ1_0 groups: {tot_groups}  ({tot_groups * 28 / 1e9:.3f} GB)")
for k, v in tot_bits.items():
    b = v / tot_groups
    print(f"  scale coding '{k}': {b:.2f} bit / group instead of 16 -> saves {(16 - b) / 8 * tot_groups / 1e6:.0f} MB = {100 * (16 - b) / (28 * 8):.2f}% of the weight bytes")
