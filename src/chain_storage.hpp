// Included inside Engine. No checkpoints are live between verification
// steps. Repack the former four-wide scratch for 32 of 48 recurrent
// layers and allocate only the remaining 16. Live slot pointers stay put.
bool grow_chain_storage() {
    constexpr int wide = 6;
    constexpr size_t stride = wide * (conv_words + state_words);
    size_t layers = 0;
    float* first = nullptr;
    for (auto p : pair_backup) if (p) {
        if (!first) first = p;
        ++layers;
    }
    const size_t reuse = layers * prefix_capacity / wide;
    const size_t bytes = (layers - reuse) * stride * sizeof(float);
    float* extra;
    if (!allocate_chain_storage(&extra, bytes)) return false;
    size_t i = 0;
    for (auto& p : pair_backup) if (p) {
        p = i < reuse ? first + i * stride : extra + (i - reuse) * stride;
        ++i;
    }
    dev_bytes += bytes;
    prefix_capacity = wide;
    return true;
}
