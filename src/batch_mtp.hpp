// Included inside Engine. One speculative token per active stream. Keep both
// target rows on the narrow path and allocate rollback space once per tile.
static constexpr int pair_width = 4;
static constexpr size_t conv_words = 3 * QKV, state_words = 48 * 128 * 128;
bool verifying_pairs = false;
std::vector<float*> pair_backup;
std::vector<int> pair_lengths;
float *pair_hidden = nullptr, *pair_work = nullptr;
half *pair_k = nullptr, *pair_v = nullptr;

int pair_init() {
    if (!mtp.ok || lengths.empty()) return -1;
    if (pair_hidden) return 0;
    const size_t cap = lengths.size(), kv = cap * kv_bytes() / sizeof(float);
    size_t words = 2 * kv + cap * D_MODEL +
        pair_width * (5 * D_MODEL + 14336 + D_INNER + 3 * D_FF);
    for (auto& l : batch_layers) if (l.recr) words += pair_width * (conv_words + state_words);
    float* base;
    if (cudaMalloc(&base, words * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    dev_bytes += words * sizeof(float);
    CK(cudaMemsetAsync(base, 0, 2 * kv * sizeof(float), st));
    pair_k = reinterpret_cast<half*>(base); base += kv;
    pair_v = reinterpret_cast<half*>(base); base += kv;
    pair_hidden = base; base += cap * D_MODEL;
    pair_lengths.resize(cap);
    for (auto& l : batch_layers) {
        pair_backup.push_back(l.recr ? base : nullptr);
        if (l.recr) base += pair_width * (conv_words + state_words);
    }
    pair_work = base;
    return 0;
}

void pair_fill(int s, const float* h, const int* ids, int n, int pos) {
    const size_t off = s * kv_bytes() / sizeof(half);
    half *k = pair_k + off, *v = pair_v + off;
    std::swap(k, mtp.kc); std::swap(v, mtp.vc);
    mtp_catchup(h, ids, n, pos);
    std::swap(k, mtp.kc); std::swap(v, mtp.vc);
}

void pair_copy(float* dst, const float* src, size_t words = D_MODEL) {
    CK(cudaMemcpyAsync(dst, src, words * sizeof(float), cudaMemcpyDeviceToDevice, st));
}

int pair_prefill(int K, const int* ids, int s, int pos, int* next) {
    if (!ids || !next || K < 1 || K > kmax || s < 0 || s >= (int) lengths.size() ||
        pos < 0 || pos > ctx - K || (pos && (pair_lengths.empty() || pair_lengths[s] != pos))) return -1;
    int rc = pair_init();
    if (rc) return rc;
    int slots[KMAX], positions[KMAX];
    for (int i = 0; i < K; ++i) { slots[i] = s; positions[i] = pos + i; }
    if (batch_step(K, ids, slots, positions, next, nullptr, true)) return -1;
    float* last = pair_hidden + s * D_MODEL;
    if (pos) pair_fill(s, last, ids, 1, pos);
    if (K > 1) pair_fill(s, hlast, ids + 1, K - 1, pos + 1);
    pair_copy(last, hlast + (K - 1) * D_MODEL);
    pair_lengths[s] = pos + K;
    return 0;
}

// The draft cache starts at position one. Reuse trunk scratch before
// verification starts, keeping the draft head output in float.
void pair_attention(int B, const int* slots, const int* pos, const float* yq, float* a, bool grouped) {
    auto& m = mtp;
    if (grouped && B > 1 && as_ver == 2 && mtp_part) {
        CK(cudaMemcpyAsync(batch_slots, slots, B * sizeof(int), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(batch_pos, pos, B * sizeof(int), cudaMemcpyHostToDevice, st));
        const AttentionRows rows{batch_slots, batch_pos};
        const int splits = *std::max_element(pos, pos+B) / asp + 1;
        auto* ml = reinterpret_cast<float2*>(batch_scratch + (size_t) B * D_INNER * splits);
        auto run = as_nb == 2 ? (kv8 ? &Engine::batch_decode<2,true,true> : &Engine::batch_decode<2,false,true>)
                              : (kv8 ? &Engine::batch_decode<1,true,true> : &Engine::batch_decode<1,false,true>);
        if (batch_attn_buffers != as_nb) {
            (this->*run)(rows, pair_k, pair_v, batch_scratch, ml, B, splits, true);
            batch_attn_buffers = as_nb;
        }
        attn_prep_kernel<1,true><<<dim3(32,B), 256, 0, st>>>(yq, 1, 14336, m.qnorm, m.knorm,
            Q, gate, pair_k, pair_v, ctx, 0, rope_base, 0, rows, 1 << 30, kv8);
        (this->*run)(rows, pair_k, pair_v, batch_scratch, ml, B, splits, false);
        attn_split_combine<<<dim3(24,B), 256, 0, st>>>(batch_scratch, ml, gate, a, batch_pos, 0, asp, splits);
        return;
    }
    for (int i = 0; i < B; ++i) {
        const size_t off = slots[i] * kv_bytes() / sizeof(half);
        half *k = pair_k + off, *v = pair_v + off;
        attn_prep_kernel<1><<<32, 256, 0, st>>>(yq + i * 14336, 1, 14336, m.qnorm, m.knorm,
            m.Q, m.gateb, k, v, ctx, pos[i], rope_base, 0, nullptr, 1 << 30, (int) kv8);
        attn(m.Q, m.gateb, k, v, pos[i], a + i * D_INNER, 1, 1);
    }
}

void pair_propose(int B, const int* ids, const int* slots, const int* pos, int* draft) {
    auto& m = mtp;
    float *cat = pair_work, *y0 = cat + 2 * B * D_MODEL, *yn = y0 + B * D_MODEL,
          *y1 = yn + B * D_MODEL, *yq = y1 + B * D_MODEL, *a = yq + B * 14336,
          *gu = a + B * D_INNER, *fs = gu + 2 * B * D_FF;
    embed_gpu(ids, B, yn);
    for (int i = 0; i < B; ++i) pair_copy(y1 + i * D_MODEL, pair_hidden + slots[i] * D_MODEL);
    norm(yn, nullptr, nullptr, m.enorm, cat, 2 * D_MODEL, B);
    norm(y1, nullptr, nullptr, m.hnorm, cat + D_MODEL, 2 * D_MODEL, B);
    q4mv(m.eh, cat, y0, D_MODEL, B);
    norm(y0, nullptr, nullptr, m.attn_norm, yn, D_MODEL, B);
    q4mv(m.qkv, yn, yq, 14336, B);
    static const bool grouped = getenv("TR_GROUP_DRAFT_ATTN") && atoi(getenv("TR_GROUP_DRAFT_ATTN")) == 1;
    pair_attention(B, slots, pos, yq, a, grouped);
    q4mv(m.wo, a, yn, D_MODEL, B);
    norm(y0, yn, y1, m.post_norm, yn, D_MODEL, B);
    q4mv(m.gu, yn, gu, 2 * D_FF, B);
    for (int i = 0; i < B; ++i)
        swiglu_kernel<<<(D_FF + 255) / 256, 256, 0, st>>>(gu + 2*i*D_FF, gu + (2*i+1)*D_FF, fs + i*D_FF, D_FF);
    q4mv(m.down, fs, y0, D_MODEL, B);
    norm(y1, y0, y0, m.head_norm, yn, D_MODEL, B, slot(128));
    prep(0, y0, D_MODEL, D_MODEL, 0, 0, signs[0], m.head_norm, 0, nullptr, B);
    lm_head(B, slot(128), y_logits);
    argmax_gpu(y_logits, B, out.yrows);
    sync();
    for (int i = 0; i < B; ++i) draft[i] = argmax_tok(am_host[i]);
}

int pair_step(int B, const int* ids, const int* slots, const int* pos, int* pairs, int* counts) {
    if (!ids || !slots || !pos || !pairs || !counts || B < 1 || B > (int) lengths.size() || !pair_hidden) return -1;
    bool seen[KMAX] = {};
    for (int i = 0; i < B; ++i) {
        int s = slots[i];
        if (s < 0 || s >= (int) lengths.size() || seen[s] || pos[i] < 1 || pos[i] >= ctx - 1 ||
            lengths[s] != pos[i] || pair_lengths[s] != pos[i] || ids[i] < 0 || ids[i] >= n_vocab) return -1;
        seen[s] = true;
    }
    while (B) {
        const int n = std::min(B, pair_width);
        int draft[pair_width], t[2*pair_width], ss[2*pair_width], pp[2*pair_width], end = 0;
        pair_propose(n, ids, slots, pos, draft);
        for (int i = 0; i < n; ++i) {
            t[2*i] = ids[i]; t[2*i+1] = draft[i];
            ss[2*i] = ss[2*i+1] = slots[i];
            pp[2*i] = pos[i]; pp[2*i+1] = pos[i]+1;
            end = std::max(end, pos[i]+2);
        }
        verifying_pairs = true;
        batch_forward(2*n, t, ss, pp, pairs, nullptr, end, false, false);
        verifying_pairs = false;
        for (int i = 0; i < n; ++i) {
            const int s = slots[i], accepted = draft[i] == pairs[2*i];
            counts[i] = 1 + accepted;
            if (accepted) pair_fill(s, hlast + 2*i*D_MODEL, draft+i, 1, pos[i]+1);
            else {
                pairs[2*i+1] = -1;
                // Attention reads only the committed prefix. Recurrent state
                // needs the intermediate result from before the rejected row.
                for (size_t j = 0; j < batch_layers.size(); ++j) if (float* p = pair_backup[j]) {
                    auto& l = batch_layers[j];
                    pair_copy(l.conv[0] + s*conv_words, p + i*conv_words, conv_words);
                    pair_copy(l.gdn[0] + s*state_words, p + pair_width*conv_words + i*state_words, state_words);
                }
            }
            pair_copy(pair_hidden + s*D_MODEL, hlast + (2*i+accepted)*D_MODEL);
            lengths[s] = pair_lengths[s] = pos[i] + counts[i];
        }
        B -= n; ids += n; slots += n; pos += n; pairs += 2*n; counts += n;
    }
    sync();
    return 0;
}
