// nvcc -O3 --use_fast_math -std=c++17 -arch=sm_90 tools/check_recurrence.cu -o check
#include "../src/engine.cu"
#include <random>

template<class T> T* managed(size_t n) {
    T* p;
    CK(cudaMallocManaged(&p, n * sizeof(T)));
    return p;
}

int main() {
    constexpr int N = 128, C = 3 * QKV, S = 48 * 128 * 128, R = QKV + D_INNER, P = 3;
    std::mt19937 rng(193);
    auto data = [&](size_t n) {
        float* p = managed<float>(n);
        for (size_t i = 0; i < n; ++i) p[i] = (int(rng() % 201) - 100) * .001f;
        return p;
    };
    auto check = [](const char* what, float* x, float* y, size_t n) {
        for (size_t i = 0; i < n; ++i)
            if (!std::isfinite(x[i]) || memcmp(x+i, y+i, sizeof(float))) {
                fprintf(stderr, "%s[%zu] batch=%a single=%a\n", what, i, x[i], y[i]);
                exit(1);
            }
    };
    auto slots = managed<int>(N), pos = managed<int>(N);
    auto c = data(N*C), s = data(N*S), cr = managed<float>(N*C), sr = managed<float>(N*S);
    memcpy(cr, c, N*C*sizeof(float));
    memcpy(sr, s, N*S*sizeof(float));
    auto ck = data(4*QKV), dt = data(48), a = data(48), g = data(N*GATE96), y = data(N*P*R);
    auto q = data(N*QKV), qr = data(N*QKV), o = data(N*D_INNER), ref = data(N*D_INNER);
    auto z = data(N*R), zr = data(N*R);
    int next[N] = {};
    auto run = [&](std::vector<int> ids, std::vector<int> positions) {
        const int K = ids.size();
        for (int i=0; i<K; ++i) {
            const int slot = ids[i], pos_i = positions[i];
            if (next[slot] && pos_i && pos_i != next[slot]) {
                fprintf(stderr, "slot %d expected position %d, got %d\n", slot, next[slot], pos_i);
                exit(1);
            }
            next[slot] = pos_i + 1;
        }
        std::copy(ids.begin(), ids.end(), slots);
        std::copy(positions.begin(), positions.end(), pos);
        // Missing writes must fail even when a row repeats the last input.
        for (float* p : {q, qr}) memset(p, 0xff, K*QKV*sizeof(float));
        for (float* p : {o, ref}) memset(p, 0xff, K*D_INNER*sizeof(float));
        if (K<=8) for (float* p : {z, zr}) memset(p, 0xff, K*R*sizeof(float));
        // Dirty reset slots must not contribute any old samples or state.
        // Poison both copies before the single path explicitly clears its own.
        for (int i=0; i<K; ++i) if (!positions[i]) {
            for (float* pool : {c, cr}) memset(pool + ids[i]*C, 0xff, C*sizeof(float));
            for (float* pool : {s, sr}) memset(pool + ids[i]*S, 0xff, S*sizeof(float));
        }
        constexpr int verify_width = 2;  // No rollback prefixes in plain batches.
        batch_conv_kernel<1><<<dim3(80,K),128>>>(y,P,R,ck,c,q,K<=8 ? z : nullptr,K,slots,pos,nullptr,verify_width);
        batch_gdn_kernel<<<dim3(48,16,K),256>>>(q,g,dt,a,s,o,K,slots,pos,nullptr,verify_width);
        CK(cudaGetLastError());
        for (int i=0; i<K; ++i) {
            float *ci = cr + ids[i]*C, *si = sr + ids[i]*S;
            if (!positions[i]) {
                CK(cudaMemset(ci, 0, C*sizeof(float)));
                CK(cudaMemset(si, 0, S*sizeof(float)));
            }
            convqk_kernel<1,1><<<80,128>>>(y+i*P*R,P,R,ck,ci,ci,qr+i*QKV,nullptr,nullptr,1,K<=8 ? zr+i*R : nullptr,0);
            gdn_kernel<1><<<dim3(48,16),256>>>(qr+i*QKV,g+i*GATE96,dt,a,si,si,ref+i*D_INNER,1,0);
        }
        CK(cudaDeviceSynchronize());
        check("conv",c,cr,N*C);
        check("state",s,sr,N*S);
        check("qkv",q,qr,K*QKV);
        check("out",o,ref,K*D_INNER);
        if (K<=8) for (int i=0;i<K;++i) check("z",z+i*R+QKV,zr+i*R+QKV,D_INNER);
        printf("K=%d bitwise equal\n", K);
    };
    run({7,0,4,2,8,5,1,6}, {17,0,5,1023,4,61,2,8});
    run({6,1,5,8,2,4,0,7}, {9,3,0,5,1024,6,1,18});
    run({5,5,5,8,8,2,4,0,7}, {1,2,3,6,7,1025,7,2,19});

    // Slot 3 and slots 9..127 are fresh. Advance older slots at their own
    // positions, then replace a sparse subset after the full-width step.
    for (int width : {32,64,128,8}) {
        std::vector<int> ids, positions;
        for (int i=0; i<width; ++i) {
            int slot = (17*i + 7) % (width == 8 ? N : width);
            const bool replace = width == 8 && i % 2 == 0;
            ids.push_back(slot);
            positions.push_back(replace ? 0 : next[slot]);
        }
        run(ids, positions);
    }
}
