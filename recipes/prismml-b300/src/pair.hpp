// Included in Engine. Preserve the single-stream chunk size and reduction order.
int pair_slots[4] = {-1, -1, -1, -1};
int pair_count = 0;
const bool group_conv = getenv("TR_GROUP_CONV") && atoi(getenv("TR_GROUP_CONV")) == 1;
#include "pair_attention.hpp"

void pair_recurrent(Layer& b, int pos) {
    const int parts = eff_parts(b.A, 128 * pair_count);
    const int4 slots = make_int4(pair_slots[0], pair_slots[1], pair_slots[2], pair_slots[3]);
    if (group_conv) {
        convqk_wide_kernel<16, true><<<dim3(80, 8, pair_count), 128, 0, st>>>(
            ybuf, parts, b.A.yrows, b.conv_k, b.conv[0], b.conv[0], qkv, 128, slots, !pos);
    } else for (int i = 0; i < pair_count; ++i) {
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
    gdn_wide_kernel<GDN_TT, GDN_NTH, true><<<dim3(48, 128 / (GDN_NTH / GDN_L * GDN_CPT), pair_count),
        GDN_NTH, 0, st>>>(qkv, b.g_raw, b.dt_bias, b.ssm_a, b.gdn[0], b.gdn[0], gout,
                          128, slots, group_conv && !pos);
}

int prefill_group(const int* tokens, const int* slots, int count, int pos, int* next, float* logits = nullptr) {
    const int rows = count * 128;
    if (kmax < rows || !tokens || !slots || pos < 0 || pos > ctx - 128) return -1;
    for (int i = 0; i < count; ++i) {
        int s = slots[i];
        if (s < 0 || s >= (int) lengths.size() || (pos && lengths[s] != pos)) return -1;
        for (int j = 0; j < i; ++j) if (slots[j] == s) return -1;
    }
    for (int i = 0; i < rows; ++i)
        if (tokens[i] < 0 || tokens[i] >= n_vocab) return -1;
    pair_count = count;
    for (int i = 0; i < count; ++i) pair_slots[i] = slots[i];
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
            if (forced[slots[i]]) mask_bonsai_eog<<<1, 5, 0, st>>>(y_logits, out.yrows, 1u);
            if (logits) CK(cudaMemcpyAsync(logits + (size_t)i*n_vocab, y_logits,
                                            n_vocab * sizeof(float), cudaMemcpyDeviceToHost, st));
            argmax_kernel<<<128, 256, 0, st>>>(y_logits, out.yrows, n_vocab, am + i);
        }
        CK(cudaMemcpyAsync(am_host, am, count * sizeof(ssq_t), cudaMemcpyDeviceToHost, st));
    }
    sync();
    if (next) for (int i = 0; i < count; ++i) next[i] = argmax_tok(am_host[i]);
    for (int i = 0; i < count; ++i) lengths[slots[i]] = pos + 128;
    if (!pair_lengths.empty()) for (int i = 0; i < count; ++i) pair_lengths[slots[i]] = 0;
    return 0;
}
