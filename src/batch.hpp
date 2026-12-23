// Included inside Engine. The ordinary step and its graphs retain their own state.
std::vector<Layer> batch_layers;
std::vector<int> lengths;
int* batch_slots = nullptr;
int* batch_pos = nullptr;
float* prompt_conv = nullptr;
float* batch_scratch = nullptr;
int batch_max_len = 0;

int batch_init(int capacity) {
    if (capacity < 1 || capacity > KMAX || !lengths.empty()) return -1;
    const size_t conv = 3 * QKV, state = 48 * 128 * 128, kv = kv_bytes() / sizeof(float);
    const size_t words = capacity * (48 * (conv + state) + 32 * kv)
                       + batch_attention_floats(kmax, ctx) + 2 * KMAX + conv;
    float* base;
    if (cudaMalloc(&base, words * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    dev_bytes += words * sizeof(float);
    batch_slots = reinterpret_cast<int*>(base);
    batch_pos = batch_slots + KMAX;
    base += 2 * KMAX;
    batch_layers = L;
    for (auto& y : batch_layers) {
        if (y.recr) {
            y.conv[0] = base; base += capacity * conv;
            y.gdn[0] = base; base += capacity * state;
        } else {
            y.kc = reinterpret_cast<half*>(base); base += capacity * kv;
            y.vc = reinterpret_cast<half*>(base); base += capacity * kv;
        }
    }
    prompt_conv = base;
    batch_scratch = base + conv;
    lengths.resize(capacity);
    return 0;
}

int batch_step(int K, const int* tokens, const int* slots, const int* positions,
               int* next, float* logits, bool last_only = false) {
    if (!tokens || !slots || !positions || !next || K < 1 || K > kmax) return -1;
    auto updated = lengths;
    const int end = plan_rows(K, tokens, slots, positions, n_vocab, ctx, updated);
    if (end < 0) return -1;
    if (last_only) {
        // A single prompt can reuse the original wide kernels, including their
        // reduction order. Never capture a graph with temporary slot pointers.
        const int s = slots[0];
        auto prompt = batch_layers;
        for (auto& y : prompt) {
            if (y.recr) {
                y.conv[0] += (size_t) s * 3 * QKV;
                y.gdn[0] += (size_t) s * 48 * 128 * 128;
                y.conv[1] = y.conv[0];
                // Wide convolution spans blocks. Preserve the old history until
                // all blocks have read it, even when the last tile runs first.
                if (K > 8) y.conv[cur] = prompt_conv;
                y.gdn[1] = y.gdn[0];
                if (!positions[0]) {
                    CK(cudaMemsetAsync(y.conv[cur ^ 1], 0, 3 * QKV * sizeof(float), st));
                    CK(cudaMemsetAsync(y.gdn[0], 0, 48 * 128 * 128 * sizeof(float), st));
                }
            } else {
                y.kc += s * kv_bytes() / sizeof(half);
                y.vc += s * kv_bytes() / sizeof(half);
            }
        }
        embed_upload(tokens, K, positions[0]);
        L.swap(prompt);
        step_body(K, positions[0], 2);
        L.swap(prompt);
        sync();
        next[0] = argmax_tok(am_host[logit_rows(K)-1]);
        lengths.swap(updated);
        return 0;
    }
    CK(cudaMemcpyAsync(batch_slots, slots, K * sizeof(int), cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(batch_pos, positions, K * sizeof(int), cudaMemcpyHostToDevice, st));
    embed_upload(tokens, K, 0);
    batch_max_len = end;
    step_body(K, 0, 0);
    batch_max_len = 0;

    // Keep the head's partitioning and workspace identical to narrow verification.
    for (int i = 0; i < K; ) {
        int n = std::min(KLOG, K - i);
        if (logit_rows(n) != n) n = 4;
        prep(0, rx + (size_t) i * D_MODEL, D_MODEL, D_MODEL, 0, 0, signs[0], out_norm, 0, nullptr, n);
        lm_head(n, slot(128) + i, y_logits);
        CK(cudaMemsetAsync(am + i, 0, n * sizeof(ssq_t), st));
        argmax_kernel<<<dim3(128, n), 256, 0, st>>>(y_logits, out.yrows, n_vocab, am + i);
        if (logits) CK(cudaMemcpy2DAsync(logits + (size_t) i * n_vocab, n_vocab * sizeof(float),
            y_logits, out.yrows * sizeof(float), n_vocab * sizeof(float), n, cudaMemcpyDeviceToHost, st));
        i += n;
    }
    CK(cudaMemcpyAsync(am_host, am, K * sizeof(ssq_t), cudaMemcpyDeviceToHost, st));
    sync();
    for (int i = 0; i < K; ++i) next[i] = argmax_tok(am_host[i]);
    lengths.swap(updated);
    return 0;
}
