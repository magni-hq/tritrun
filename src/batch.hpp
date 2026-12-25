// Included inside Engine. The ordinary step and its graphs retain their own state.
std::vector<Layer> batch_layers;
std::vector<int> lengths;
int* batch_slots = nullptr;
int* batch_pos = nullptr;
float* batch_scratch = nullptr;
int batch_max_len = 0;

const bool replay_enabled = BatchReplay::enabled();
BatchReplay replay;
struct DecodeGraph {
    cudaGraphExec_t exec = nullptr;
    ~DecodeGraph() { if (exec) cudaGraphExecDestroy(exec); }
} decode_graph;

void batch_body(int K, bool with_logits) {
    auto eager = [&]() { step_body(K, 0, 0); };
    if (!replay_enabled || !use_graphs || cap_only || g_prof || tns ||
        verifying_pairs || with_logits || batch_attn_buffers != as_nb) {
        eager();
        return;
    }
    // Position and slot arrays are refreshed on the stream before replay.
    // The split count also determines the scratch offset in batch_attention.
    auto& exec = decode_graph.exec;
    auto action = replay.select(K, (batch_max_len + asp - 1) / asp, cur, exec != nullptr);
    if (action == BatchReplay::eager) { eager(); return; }
    if (action == BatchReplay::capture) {
        if (exec) { CK(cudaGraphExecDestroy(exec)); exec = nullptr; }
        cudaGraph_t graph = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        eager();
        CK(cudaStreamEndCapture(st, &graph));
        auto status = cudaGraphInstantiate(&exec, graph, 0);
        CK(cudaGraphDestroy(graph));
        if (status == cudaErrorMemoryAllocation) {
            cudaGetLastError();
            exec = nullptr;
            eager();
            return;
        }
        CK(status);
        if (getenv("TR_BATCH_GRAPH_LOG"))
            fprintf(stderr, "batch graph captured width=%d splits=%d\n", K, replay.parts);
    }
    // Never retry a launched graph. It writes recurrent state in place.
    CK(cudaGraphLaunch(exec, st));
}

int batch_init(int capacity) {
    if (capacity < 1 || capacity > KMAX || !lengths.empty()) return -1;
    const size_t conv = 3 * QKV, state = 48 * 128 * 128, kv = kv_bytes() / sizeof(float);
    const size_t words = capacity * (48 * (conv + state) + 32 * kv)
                       + batch_attention_floats(kmax, ctx) + 2 * KMAX;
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
    batch_scratch = base;
    lengths.resize(capacity);
    return 0;
}

int batch_step(int K, const int* tokens, const int* slots, const int* positions,
               int* next, float* logits, bool last_only = false, bool prefix_only = false) {
    if (prefix_only && (!last_only || logits)) return -1;
    if (!tokens || !slots || !positions || !next || K < 1 || K > kmax) return -1;
    auto updated = lengths;
    const int end = plan_rows(K, tokens, slots, positions, n_vocab, ctx, updated);
    if (end < 0) return -1;
    // Validate the full request before advancing even the first tile. Wide
    // projections can round differently from isolated greedy generation.
    // Keep prompt-only prefill on the original path used by generate().
    static const bool wide = getenv("TR_BATCH_WIDE") && atoi(getenv("TR_BATCH_WIDE")) == 1;
    if (!wide && !last_only) {
        for (int i = 0; i < K; ) {
            const int n = stream_tile(slots + i, K - i, exact_grid ? KMAX : 8);
            const int limit = 1 + *std::max_element(positions + i, positions + i + n);
            batch_forward(n, tokens + i, slots + i, positions + i, next + i,
                          logits ? logits + (size_t) i * n_vocab : nullptr,
                          limit, n > 1 && slots[i] == slots[i+1], false);
            i += n;
        }
    } else {
        batch_forward(K, tokens, slots, positions, prefix_only ? nullptr : next, logits, end, last_only, last_only);
    }
    lengths.swap(updated);
    if (!pair_lengths.empty()) for (int i = 0; i < K; ++i) pair_lengths[slots[i]] = 0;
    return 0;
}

void batch_forward(int K, const int* tokens, const int* slots, const int* positions,
                   int* next, float* logits, int end, bool single_prompt, bool last_only) {
    if (single_prompt) {
        // A single prompt can reuse the original wide kernels, including their
        // reduction order. Never capture a graph with temporary slot pointers.
        const int s = slots[0];
        auto prompt = batch_layers;
        for (auto& y : prompt) {
            if (y.recr) {
                y.conv[0] += (size_t) s * 3 * QKV;
                y.gdn[0] += (size_t) s * 48 * 128 * 128;
                y.conv[1] = y.conv[0];
                y.gdn[1] = y.gdn[0];
                if (!positions[0]) {
                    CK(cudaMemsetAsync(y.conv[0], 0, 3 * QKV * sizeof(float), st));
                    CK(cudaMemsetAsync(y.gdn[0], 0, 48 * 128 * 128 * sizeof(float), st));
                }
            } else {
                y.kc += s * kv_bytes() / sizeof(half);
                y.vc += s * kv_bytes() / sizeof(half);
            }
        }
        embed_upload(tokens, K, positions[0]);
        L.swap(prompt);
        step_body(K, positions[0], last_only && next ? 2 : 0);
        L.swap(prompt);
        if (last_only) {
            sync();
            if (next) next[0] = argmax_tok(am_host[logit_rows(K)-1]);
            return;
        }
    } else {
        CK(cudaMemcpyAsync(batch_slots, slots, K * sizeof(int), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(batch_pos, positions, K * sizeof(int), cudaMemcpyHostToDevice, st));
        embed_upload(tokens, K, 0);
        batch_max_len = end;
        batch_body(K, logits != nullptr);
        batch_max_len = 0;
    }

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
}
