// Complete all projections before attention reuses ybuf for split partials.
void serial_pair_attention(Layer& b) {
    const size_t stride = kv_bytes() / sizeof(half);
    const int parts = out_parts(b.A, pair_count * 128);
    for (int i = 0; i < pair_count; ++i) {
        size_t row = i * 128, off = pair_slots[i] * stride;
        attn_prep_kernel<1><<<dim3(32, 128), 256, 0, st>>>(
            ybuf + row * parts * b.A.yrows, parts, b.A.yrows, b.qnorm, b.knorm,
            Q + row * D_INNER, gate + row * D_INNER, b.kc + off, b.vc + off,
            ctx, pair_positions[i], rope_base, 0, nullptr, 1 << 30, kv8);
    }
    for (int i = 0; i < pair_count; ++i) {
        size_t row = i * 128, off = pair_slots[i] * stride;
        attn(Q + row * D_INNER, gate + row * D_INNER, b.kc + off, b.vc + off,
             pair_positions[i], attn_out + row * D_INNER, 128, 0, nullptr);
    }
}

bool pair_configured = false;
void pair_attention(Layer& b, int pos) {
    // A shared device position would overwrite each row's own RoPE and KV offset.
    if (pair_count != 2 || aw2_ver != 2 || pair_positions[0] != pair_positions[1])
        return serial_pair_attention(b);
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
    int2 ids = make_int2(pair_slots[0], pair_slots[1]);
    attn_prep_kernel<1, false, true><<<dim3(32, 256), 256, 0, st>>>(
        ybuf, out_parts(b.A, pair_count * 128), b.A.yrows, b.qnorm, b.knorm,
        Q, gate, b.kc, b.vc, ctx, pos, rope_base, 0, ids, 1 << 30, kv8);
    attn_wide2<true>(Q, gate, b.kc, b.vc, pos, attn_out, 256, ids);
}
