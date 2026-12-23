#pragma once

// One backup per verifier row, one destination per resident user.
// The backup stores all convolution histories before the GDN matrices.
struct RestoreLayers {
    static constexpr int count = 48;
    struct Layer { const float* saved; float *conv, *gdn; };
    Layer layer[count] = {};
};

struct RestoreRows {
    static constexpr int width = 4;
    struct Row { int verifier, slot; };
    Row row[width] = {};
    int count = 0;
    void add(int verifier, int slot) { row[count++] = {verifier, slot}; }
};

struct RestoreSpan {
    static constexpr int conv = 3 * 10240, gdn = 48 * 128 * 128;
    static constexpr int threads = 256, words = threads * 4;
    static_assert(conv % words == 0 && gdn % words == 0);
    static constexpr int blocks = (conv + gdn) / words;

    bool matrix;
    int src, dst;
#ifdef __CUDACC__
    __host__ __device__
#endif
    static RestoreSpan locate(RestoreRows::Row r, int block) {
        const int k = block * words;
        if (k < conv) return {false, r.verifier * conv + k, r.slot * conv + k};
        return {true, RestoreRows::width * conv + r.verifier * gdn + (k - conv),
                      r.slot * gdn + (k - conv)};
    }
};

#ifdef __CUDACC__
// Each block copies a disjoint 4 KiB interval. Pointers and offsets are
// 16-byte aligned. Preserve the exact bit pattern, including signed zeros.
__global__ void restore_pairs(RestoreLayers layers, RestoreRows rows) {
    const auto l = layers.layer[blockIdx.y];
    const auto span = RestoreSpan::locate(rows.row[blockIdx.z], blockIdx.x);
    const uint4* src = reinterpret_cast<const uint4*>(l.saved + span.src);
    uint4* dst = reinterpret_cast<uint4*>((span.matrix ? l.gdn : l.conv) + span.dst);
    dst[threadIdx.x] = src[threadIdx.x];
}
#endif
