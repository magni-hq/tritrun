// Complete all projections before attention reuses ybuf for split partials.
void serial_pair_attention(Layer& b, int pos) {
    const size_t stride = kv_bytes() / sizeof(half);
    const int parts = out_parts(b.A, pair_count * 128);
    for (int i = 0; i < pair_count; ++i) {
        size_t row = i * 128, off = pair_slots[i] * stride;
        attn_prep_kernel<1><<<dim3(32, 128), 256, 0, st>>>(
            ybuf + row * parts * b.A.yrows, parts, b.A.yrows, b.qnorm, b.knorm,
            Q + row * D_INNER, gate + row * D_INNER, b.kc + off, b.vc + off,
            ctx, pos, rope_base, 0, (const int*) d_pos, 1 << 30, kv8);
    }
    for (int i = 0; i < pair_count; ++i) {
        size_t row = i * 128, off = pair_slots[i] * stride;
        attn(Q + row * D_INNER, gate + row * D_INNER, b.kc + off, b.vc + off,
             pos, attn_out + row * D_INNER, 128, 0, d_pos);
    }
}

bool pair_configured = false;
void pair_attention(Layer& b, int pos) {
    if (aw2_ver != 2) return serial_pair_attention(b, pos);
    if (!pair_configured) {
#define SET_PAIR(H, B) CK(cudaFuncSetAttribute(attn_wide2_kernel<H, B, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, aw2_smem(H)))
        if (kv8) {
            if (aw2_hpb == 6) SET_PAIR(6, true);
            else SET_PAIR(3, true);
        } else {
            if (aw2_hpb == 6) SET_PAIR(6, false);
            else SET_PAIR(3, false);
        }
#undef SET_PAIR
        pair_configured = true;
    }
    PromptSlots ids{};
    for (int i = 0; i < pair_count; ++i) ids.ids[i] = pair_slots[i];
    const int rows = pair_count * 128;
    attn_prep_kernel<1, false, true><<<dim3(32, rows), 256, 0, st>>>(
        ybuf, out_parts(b.A, pair_count * 128), b.A.yrows, b.qnorm, b.knorm,
        Q, gate, b.kc, b.vc, ctx, pos, rope_base, 0, ids, 1 << 30, kv8);
    attn_wide2<true>(Q, gate, b.kc, b.vc, pos, attn_out, rows, ids);
}
