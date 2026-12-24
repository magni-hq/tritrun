// Included in Engine. Preserve the single-stream chunk size and reduction order.
int pair_slots[2] = {-1, -1};
#include "pair_attention.hpp"

void pair_recurrent(Layer& b, int pos) {
    const int parts = eff_parts(b.A, 256);
    for (int i = 0; i < 2; ++i) {
        float* history = b.conv[0] + (size_t) pair_slots[i] * 3 * QKV;
        if (!pos) {
            CK(cudaMemsetAsync(history, 0, 3 * QKV * sizeof(float), st));
            CK(cudaMemsetAsync(b.gdn[0] + (size_t) pair_slots[i] * 48 * 128 * 128,
                               0, 48 * 128 * 128 * sizeof(float), st));
        }
        convqk_wide_kernel<16><<<dim3(80, 8), 128, 0, st>>>(
            ybuf + (size_t) i * 128 * parts * b.A.yrows, parts, b.A.yrows, b.conv_k,
            history, history, qkv + i * 128 * QKV, 128);
    }
    gdn_wide_kernel<GDN_TT, GDN_NTH, true><<<dim3(48, 128 / (GDN_NTH / GDN_L * GDN_CPT), 2),
        GDN_NTH, 0, st>>>(qkv, b.g_raw, b.dt_bias, b.ssm_a, b.gdn[0], b.gdn[0], gout,
                          128, pair_slots[0], pair_slots[1]);
}

int prefill_pair(const int* tokens, int a, int b, int pos, int* next) {
    if (kmax < 256 || !tokens || pos < 0 || pos > ctx - 128 || a == b) return -1;
    for (int s : {a, b})
        if (s < 0 || s >= (int) lengths.size() || (pos && lengths[s] != pos)) return -1;
    for (int i = 0; i < 256; ++i)
        if (tokens[i] < 0 || tokens[i] >= n_vocab) return -1;
    pair_slots[0] = a;
    pair_slots[1] = b;
    embed_upload(tokens, 256, pos);
    step_body(256, pos, 0);
    pair_slots[0] = pair_slots[1] = -1;
    if (next) {
        CK(cudaMemsetAsync(am, 0, 2 * sizeof(ssq_t), st));
        for (int i = 0; i < 2; ++i) {
            const int r = 128 * (i + 1) - 1;
            prep(0, rx + r * D_MODEL, D_MODEL, D_MODEL, 0, 0, signs[0], out_norm, 0, nullptr, 1);
            lm_head(1, slot(128) + r, y_logits);
            argmax_kernel<<<128, 256, 0, st>>>(y_logits, out.yrows, n_vocab, am + i, logit_masks(i ? &b : &a, 1));
        }
        CK(cudaMemcpyAsync(am_host, am, 2 * sizeof(ssq_t), cudaMemcpyDeviceToHost, st));
    }
    sync();
    if (next) for (int i = 0; i < 2; ++i) next[i] = argmax_tok(am_host[i]);
    if (!pair_lengths.empty()) pair_lengths[a] = pair_lengths[b] = 0;
    lengths[a] = lengths[b] = pos + 128;
    return 0;
}
