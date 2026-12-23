// Included inside Engine. A tile uses at most four prefixes through depth
// two, or six for two depth-three streams. No prefix survives a tile.
int prefix_capacity = 4;

int reserve_prefixes(int users, int depth) {
    if (depth < 3 || users < 2 || prefix_capacity == 6) return 0;

    // Repartition the original contiguous scratch by whole layers. For 48
    // recurrent layers, 48 x 4 becomes 32 x 6 and only 16 x 6 are new.
    size_t layers = 0;
    float* first = nullptr;
    for (auto p : pair_backup) if (p) {
        if (!first) first = p;
        ++layers;
    }
    constexpr size_t stride = 6 * (conv_words + state_words);
    const size_t reuse = layers * prefix_capacity / 6;
    const size_t bytes = (layers - reuse) * stride * sizeof(float);
    float* extra;
    if (cudaMalloc(&extra, bytes) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    dev_bytes += bytes;
    size_t i = 0;
    for (auto& p : pair_backup) if (p) {
        p = i < reuse ? first + i * stride : extra + (i - reuse) * stride;
        ++i;
    }
    prefix_capacity = 6;
    return 0;
}
