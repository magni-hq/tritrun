#include "chain_grid.hpp"
int verify_width = 2;
static_assert(KLOG >= 8, "proposal logits capacity");
static constexpr size_t conv_words = 3 * QKV, state_words = 48 * 128 * 128;
bool verifying_pairs = false;
std::vector<float*> pair_backup;
std::vector<int> pair_lengths;
float *pair_hidden = nullptr, *pair_work = nullptr;
half *pair_k = nullptr, *pair_v = nullptr;

int pair_init() {
    if (!mtp.ok || lengths.empty()) return -1;
    if (pair_hidden) return 0;
    if (!configure_chain_grid(getenv("TR_CHAIN_VERIFY_ROWS"), lengths.size(), getenv("TR_CHAIN_PROPOSE_ROWS"))) return -1;
    const size_t cap = lengths.size(), kv = cap * kv_bytes() / sizeof(float);
    size_t words = 2 * kv + cap * D_MODEL +
        proposal_capacity * (5 * D_MODEL + 14336 + D_INNER + 3 * D_FF);
    for (auto& l : batch_layers) if (l.recr) words += prefix_capacity * (conv_words + state_words);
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
        if (l.recr) base += prefix_capacity * (conv_words + state_words);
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
    if (!ids || !next || K < 1 || K > 128 || K > kmax || s < 0 || s >= (int) lengths.size() ||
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

void pair_propose(int B, const int* ids, const int* slots, const int* pos, int* draft, bool again) {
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
    for (int i = 0; i < B; ++i) {
        const size_t off = slots[i] * kv_bytes() / sizeof(half);
        half *k = pair_k + off, *v = pair_v + off;
        attn_prep_kernel<1><<<32, 256, 0, st>>>(yq + i * 14336, 1, 14336, m.qnorm, m.knorm,
            m.Q, m.gateb, k, v, ctx, pos[i], rope_base, 0, nullptr, 1 << 30, (int) kv8);
        attn(m.Q, m.gateb, k, v, pos[i], a + i * D_INNER, 1, 1);
    }
    q4mv(m.wo, a, yn, D_MODEL, B);
    norm(y0, yn, y1, m.post_norm, yn, D_MODEL, B);
    q4mv(m.gu, yn, gu, 2 * D_FF, B);
    for (int i = 0; i < B; ++i)
        swiglu_kernel<<<(D_FF + 255) / 256, 256, 0, st>>>(gu + 2*i*D_FF, gu + (2*i+1)*D_FF, fs + i*D_FF, D_FF);
    q4mv(m.down, fs, y0, D_MODEL, B);
    norm(y1, y0, y0, m.head_norm, yn, D_MODEL, B, slot(128));
    // The next proposal consumes the normalized hidden, just like mtp_row.
    // Verification replaces it with a true target hidden even on rejection.
    if (again) for (int i = 0; i < B; ++i)
        pair_copy(pair_hidden + slots[i] * D_MODEL, yn + i * D_MODEL);
    prep(0, y0, D_MODEL, D_MODEL, 0, 0, signs[0], m.head_norm, 0, nullptr, B);
    lm_head(B, slot(128), y_logits);
    argmax_gpu(y_logits, B, out.yrows, slots);
    sync();
    for (int i = 0; i < B; ++i) draft[i] = argmax_tok(am_host[i]);
}

int pair_validate(int B, const int* ids, const int* slots, const int* pos, bool draft) const {
    // Plain rows must fit one batch_step before any other slot advances.
    // Probes split their own work into tiles.
    if (!draft && B > kmax) return -1;
    if (!ids || !slots || !pos || B < 1 || B > (int) lengths.size() || !pair_hidden) return -1;
    bool seen[KMAX] = {};
    for (int i = 0; i < B; ++i) {
        int s = slots[i];
        if (s < 0 || s >= (int) lengths.size() || seen[s] || pos[i] < 1 || pos[i] >= ctx - 1 ||
            lengths[s] != pos[i] || (draft && pair_lengths[s] != pos[i]) || ids[i] < 0 || ids[i] >= n_vocab) return -1;
        seen[s] = true;
    }
    return 0;
}

int pair_probe(int B, const int* ids, const int* slots, const int* pos, int* pairs, double* probe,
               const int* keep = nullptr) {
    // A mixed group must fit one decode tile. Return 1 before mutation
    // when the caller must use separate active and retired calls.
    if (keep && B > (exact_grid ? kmax : std::min(8, kmax))) return 1;
    if (!pairs || !probe || pair_validate(B, ids, slots, pos, !keep)) return -1;
    if (keep) {
        for (int i = 0; i < B; ++i) {
            if (keep[i] != 0 && keep[i] != 1) return -1;
            if (keep[i] && pair_lengths[slots[i]] != pos[i]) return -1;
        }
    }
    // Time only ordinary decode. Keeping the optional draft cache current
    // is calibration overhead, never part of the plain decode baseline.
    *probe = 0;
    sync();
    while (B) {
        const int n = std::min(B, exact_grid ? kmax : std::min(8, kmax));
        auto start = std::chrono::steady_clock::now();
        int rc = batch_step(n, ids, slots, pos, pairs, nullptr);
        if (rc) return rc;
        *probe += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        for (int i = 0; i < n; ++i) {
            if (keep && !keep[i]) continue;
            const int s = slots[i];
            float* last = pair_hidden + s * D_MODEL;
            pair_fill(s, last, ids + i, 1, pos[i]);
            pair_copy(last, hlast + i * D_MODEL);
            pair_lengths[s] = pos[i] + 1;
        }
        sync();
        B -= n; ids += n; slots += n; pos += n; pairs += n;
    }
    return 0;
}

#include "chain_step.hpp"
