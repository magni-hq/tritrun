// Complete both projections before attention reuses ybuf for split partials.
void pair_attention(Layer& b, int pos) {
    const size_t stride = kv_bytes() / sizeof(half);
    const int parts = out_parts(b.A, 256);
    for (int i = 0; i < 2; ++i) {
        size_t row = i * 128, off = pair_slots[i] * stride;
        attn_prep_kernel<1><<<dim3(32, 128), 256, 0, st>>>(
            ybuf + row * parts * b.A.yrows, parts, b.A.yrows, b.qnorm, b.knorm,
            Q + row * D_INNER, gate + row * D_INNER, b.kc + off, b.vc + off,
            ctx, pos, rope_base, 0, (const int*) d_pos, 1 << 30, kv8);
    }
    for (int i = 0; i < 2; ++i) {
        size_t row = i * 128, off = pair_slots[i] * stride;
        attn(Q + row * D_INNER, gate + row * D_INNER, b.kc + off, b.vc + off,
             pos, attn_out + row * D_INNER, 128, 0, d_pos);
    }
}
