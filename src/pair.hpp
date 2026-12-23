// Included in Engine. Preserve the single-stream chunk size and reduction order.
int pair_slots[4] = {-1, -1, -1, -1};
int pair_count = 0, pair_positions[4] = {};
#include "pair_attention.hpp"

void pair_recurrent(Layer& b) {
    const int parts = eff_parts(b.A, 128 * pair_count);
    for (int i = 0; i < pair_count; ++i) {
        float* history = b.conv[0] + (size_t) pair_slots[i] * 3 * QKV;
        if (!pair_positions[i]) {
            CK(cudaMemsetAsync(history, 0, 3 * QKV * sizeof(float), st));
            CK(cudaMemsetAsync(b.gdn[0] + (size_t) pair_slots[i] * 48 * 128 * 128,
                               0, 48 * 128 * 128 * sizeof(float), st));
        }
        convqk_wide_kernel<16><<<dim3(80, 8), 128, 0, st>>>(
            ybuf + (size_t) i * 128 * parts * b.A.yrows, parts, b.A.yrows, b.conv_k,
            history, history, qkv + i * 128 * QKV, 128);
    }
    gdn_wide_kernel<GDN_TT, GDN_NTH, true><<<dim3(48, 128 / (GDN_NTH / GDN_L * GDN_CPT), pair_count),
        GDN_NTH, 0, st>>>(qkv, b.g_raw, b.dt_bias, b.ssm_a, b.gdn[0], b.gdn[0], gout,
                          128, make_int4(pair_slots[0], pair_slots[1], pair_slots[2], pair_slots[3]));
}

int prefill_group(const int* tokens, const int* slots, int count, int pos, int* next) {
    const int positions[] = {pos, pos, pos, pos};
    return prefill_at(tokens, slots, positions, count, next);
}

int prefill_at(const int* tokens, const int* slots, const int* positions, int count, int* next) {
    if (!positions || (count != 2 && count != 4)) return -1;
    const int rows = count * 128;
    if (kmax < rows || !tokens || !slots) return -1;
    for (int i = 0; i < count; ++i) {
        int s = slots[i], pos = positions[i];
        if (pos < 0 || pos > ctx - 128) return -1;
        if (s < 0 || s >= (int) lengths.size() || (pos && lengths[s] != pos)) return -1;
        for (int j = 0; j < i; ++j) if (slots[j] == s) return -1;
    }
    for (int i = 0; i < rows; ++i)
        if (tokens[i] < 0 || tokens[i] >= n_vocab) return -1;
    pair_count = count;
    for (int i = 0; i < count; ++i) {
        pair_slots[i] = slots[i];
        pair_positions[i] = positions[i];
    }
    const int pos = positions[0];
    embed_upload(tokens, rows, pos);
    step_body(rows, pos, 0);
    pair_count = 0;
    for (int& slot_id : pair_slots) slot_id = -1;
    if (next) {
        CK(cudaMemsetAsync(am, 0, count * sizeof(ssq_t), st));
        for (int i = 0; i < count; ++i) {
            const int r = 128 * (i + 1) - 1;
            prep(0, rx + r * D_MODEL, D_MODEL, D_MODEL, 0, 0, signs[0], out_norm, 0, nullptr, 1);
            lm_head(1, slot(128) + r, y_logits);
            argmax_kernel<<<128, 256, 0, st>>>(y_logits, out.yrows, n_vocab, am + i);
        }
        CK(cudaMemcpyAsync(am_host, am, count * sizeof(ssq_t), cudaMemcpyDeviceToHost, st));
    }
    sync();
    if (next) for (int i = 0; i < count; ++i) next[i] = argmax_tok(am_host[i]);
    for (int i = 0; i < count; ++i) lengths[slots[i]] = positions[i] + 128;
    invalidate_draft_rows(pair_lengths, slots, count);
    return 0;
}
