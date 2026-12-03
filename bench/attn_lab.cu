// Attention lab: times the narrow-step (K <= 8) split attention + its combine, and the wide (prefill) attention, on random queries
// and KV caches of NL layers (cycled, so that the L2 is cold as in a real step), against a plain streaming read; checks every
// variant against a double-precision CPU reference and the narrow invariance (token t of a K-token step at pos == a 1-token step at
// pos + t, bit for bit).  Built and run by bench/attn_lab.py.
//   lab [L=4096,16384,32000] [K=1,2,4,8] [variants=...] [reps=5] [wide=512,2048,8192]
// A variant with TR_KV8=1 runs on an 8-bit cache (random int8 + FP16 scales per 32 dims, in the same buffers); its GB/s and '% of read'
// count the bytes it actually reads (272 per position and kv head instead of 512).
#include "engine.cu"
#include <cinttypes>

static std::vector<std::string> lsplit(const std::string& s) {
    std::vector<std::string> r; size_t a = 0;
    while (a <= s.size()) { size_t b = s.find(',', a); if (b == std::string::npos) b = s.size(); if (b > a) r.push_back(s.substr(a, b - a)); a = b + 1; }
    return r;
}
__global__ void lab_fill_h(half* p, size_t n, u32 seed, float sc) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        u32 x = (u32) ((i * 0x9E3779B97F4A7C15ull) >> 32) ^ seed; x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
        p[i] = __float2half(((int) (x % 2001) - 1000) / 1000.0f * sc);
    }
}

// 8-bit cache of one of K, V (layout at attn_prep_kernel): random int8 in [-127, 127], scales sc / 127 * (0.5 .. 1.5)
__global__ void lab_fill_q8(half* p, int ctx, u32 seed, float sc) {
    signed char* q = (signed char*) p; half* s = (half*) (q + (size_t) 4 * ctx * 256);
    const size_t n = (size_t) 4 * ctx * 256;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n + n / 32; i += (size_t) gridDim.x * blockDim.x) {
        u32 x = (u32) ((i * 0x9E3779B97F4A7C15ull) >> 32) ^ seed; x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
        if (i < n) q[i] = (signed char) ((int) (x % 255) - 127);
        else s[i - n] = __float2half(sc / 127.0f * (0.5f + (x % 1001) / 1000.0f));
    }
}
static void lab_fill(Engine* e, half* k, half* v, int ctx, int i) {
    if (e->kv8) { lab_fill_q8<<<1024, 256, 0, e->st>>>(k, ctx, 11u + i, 1.5f); lab_fill_q8<<<1024, 256, 0, e->st>>>(v, ctx, 777u + i, 1.0f); }
    else { const size_t n = (size_t) 4 * ctx * 256; lab_fill_h<<<1024, 256, 0, e->st>>>(k, n, 11u + i, 1.5f); lab_fill_h<<<1024, 256, 0, e->st>>>(v, n, 777u + i, 1.0f); }
}
// one of K, V of a layer as floats [4][ctx][256] (dequantised for the 8-bit cache)
static std::vector<float> lab_host(Engine* e, const half* d, int ctx) {
    const size_t n = (size_t) 4 * ctx * 256; std::vector<float> f(n);
    if (e->kv8) {
        std::vector<unsigned char> b(n + n / 16); CK(cudaMemcpy(b.data(), d, b.size(), cudaMemcpyDeviceToHost));
        const signed char* q = (const signed char*) b.data(); const half* s = (const half*) (b.data() + n);
        for (size_t i = 0; i < n; ++i) f[i] = __half2float(__float2half((float) q[i] * __half2float(s[i / 32])));
    } else { std::vector<half> h(n); CK(cudaMemcpy(h.data(), d, n * 2, cudaMemcpyDeviceToHost)); for (size_t i = 0; i < n; ++i) f[i] = __half2float(h[i]); }
    return f;
}

// variant: environment-like settings applied to the engine before attn_setup()
struct Var { std::string name; std::string env; };

static void set_env(const std::string& env) {      // "A=1+B=2"
    size_t a = 0;
    while (a < env.size()) {
        size_t b = env.find('+', a); if (b == std::string::npos) b = env.size();
        std::string kv = env.substr(a, b - a); size_t q = kv.find('=');
        if (q != std::string::npos) setenv(kv.substr(0, q).c_str(), kv.substr(q + 1).c_str(), 1);
        a = b + 1;
    }
}
static void clear_env(const std::string& env) {
    size_t a = 0;
    while (a < env.size()) {
        size_t b = env.find('+', a); if (b == std::string::npos) b = env.size();
        std::string kv = env.substr(a, b - a); size_t q = kv.find('=');
        if (q != std::string::npos) unsetenv(kv.substr(0, q).c_str());
        a = b + 1;
    }
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::string Ls = "4096,16384,32000", Ks = "1,2,4,8", vars_s = "base:", wide_s = "";
    int reps = 5; bool check = true;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a.rfind("L=", 0) == 0) Ls = a.substr(2); else if (a.rfind("K=", 0) == 0) Ks = a.substr(2);
        else if (a.rfind("variants=", 0) == 0) vars_s = a.substr(9); else if (a.rfind("reps=", 0) == 0) reps = atoi(a.c_str() + 5);
        else if (a.rfind("wide=", 0) == 0) wide_s = a.substr(5); else if (a == "nocheck") check = false;
    }
    std::vector<Var> vars;                         // "name:ENV1=a+ENV2=b/name2:..."
    { size_t a = 0; while (a < vars_s.size()) { size_t b = vars_s.find('/', a); if (b == std::string::npos) b = vars_s.size();
        std::string v = vars_s.substr(a, b - a); size_t q = v.find(':'); if (q != std::string::npos) vars.push_back({ v.substr(0, q), v.substr(q + 1) }); a = b + 1; } }
    cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0));
    Engine* e = new Engine();
    e->n_sm = pr.multiProcessorCount; e->cc = pr.major * 10 + pr.minor; e->cc_major = pr.major; CK(cudaStreamCreate(&e->st));
    const size_t l2 = pr.l2CacheSize;
    printf("GPU %s  SMs %d  L2 %.0f MB  smem/SM %zu KB  clock %d MHz\n", pr.name, pr.multiProcessorCount, l2 / 1048576.0, pr.sharedMemPerMultiprocessor / 1024, pr.clockRate / 1000);
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    u32* sink; CK((cudaMalloc)((void**) &sink, 64));
    double ceil_gbs = 0; {
        const size_t n = std::max((size_t) 1 << 30, 8 * l2) / 16; uint4* b; CK((cudaMalloc)((void**) &b, n * 16)); CK(cudaMemset(b, 1, n * 16));
        { const auto t0 = std::chrono::steady_clock::now(); while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 2.0) { for (int i = 0; i < 8; ++i) read_kernel<<<e->n_sm * 4, 256, 0, e->st>>>(b, n, sink); CK(cudaStreamSynchronize(e->st)); } }
        float best = 1e9;
        for (int r = 0; r < 6; ++r) { CK(cudaEventRecord(e0, e->st)); read_kernel<<<e->n_sm * 4, 256, 0, e->st>>>(b, n, sink); CK(cudaEventRecord(e1, e->st)); CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); if (r) best = std::min(best, ms); }
        ceil_gbs = n * 16 / (best * 1e-3) / 1e9; CK(cudaFree(b));
        printf("read ceiling (one kernel, %.0f MB): %.0f GB/s\n", n * 16 / 1e6, ceil_gbs);
    }
    // shared buffers (sized for the largest context)
    std::vector<int> Lv; for (auto& s : lsplit(Ls)) Lv.push_back(atoi(s.c_str()));
    std::vector<int> Kv; for (auto& s : lsplit(Ks)) Kv.push_back(atoi(s.c_str()));
    std::vector<int> Wv; for (auto& s : lsplit(wide_s)) Wv.push_back(atoi(s.c_str()));
    const int KW = KMAX;
    float *Q, *G, *O; CK((cudaMalloc)((void**) &Q, (size_t) KW * D_INNER * 4)); CK((cudaMalloc)((void**) &G, (size_t) KW * D_INNER * 4)); CK((cudaMalloc)((void**) &O, (size_t) KW * D_INNER * 4));
    { std::vector<float> h((size_t) KW * D_INNER); srand(7); for (auto& v : h) v = (rand() % 2000 - 1000) / 1000.0f; CK(cudaMemcpy(Q, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
      for (auto& v : h) v = (rand() % 1000) / 1000.0f; CK(cudaMemcpy(G, h.data(), h.size() * 4, cudaMemcpyHostToDevice)); }
    e->Q = Q; e->gate = G; e->attn_out = O;
    CK((cudaMalloc)((void**) &e->A, (size_t) 8 * (D_FF / 128) * 144)); CK((cudaMalloc)((void**) &e->d8, (size_t) 8 * (D_FF / 128) * 16)); CK((cudaMalloc)((void**) &e->sa, (size_t) 8 * (D_FF / 128) * 16));
    { std::vector<float> s(D_INNER, 1.0f); CK((cudaMalloc)((void**) &e->signs[1], D_INNER * 4)); CK(cudaMemcpy(e->signs[1], s.data(), D_INNER * 4, cudaMemcpyHostToDevice)); }
    CK((cudaMalloc)((void**) &e->d_pos, 16));
    size_t ycap = 0;
    auto ensure_ybuf = [&]() { const size_t n = std::max(e->attn_part_floats(), (size_t) KMAX * 24 * 258 * 8); if (n > ycap) { if (e->ybuf) CK((cudaFree)(e->ybuf)); CK((cudaMalloc)((void**) &e->ybuf, n * 4)); ycap = n; } e->aw2_smax = 8; };

    for (int L : Lv) {
        const int ctx = L + 256;
        const size_t kvh = (size_t) 4 * ctx * 256, kvb = kvh * 2;           // halves / bytes of one of K, V of one layer
        const int NL = (int) std::max<size_t>(2, std::min<size_t>(16, (4 * l2 + 2 * kvb - 1) / (2 * kvb)));
        std::vector<half*> kc(NL), vc(NL);
        for (int i = 0; i < NL; ++i) { CK((cudaMalloc)((void**) &kc[i], kvb)); CK((cudaMalloc)((void**) &vc[i], kvb));
            lab_fill_h<<<1024, 256, 0, e->st>>>(kc[i], kvh, 11u + i, 1.5f); lab_fill_h<<<1024, 256, 0, e->st>>>(vc[i], kvh, 777u + i, 1.0f); }
        CK(cudaStreamSynchronize(e->st));
        // read of the same bytes (one layer = keys and values of positions 0..L)
        double rd_us; {
            const size_t n = (size_t) L * 256 * 2 / 16;     // per kv head, K: L rows of 512 B; read whole arrays instead: 4 heads
            std::vector<float> t; const int N = 4 * NL;
            for (int r = 0; r < reps + 1; ++r) {
                CK(cudaEventRecord(e0, e->st));
                for (int i = 0; i < N; ++i) for (int h = 0; h < 4; ++h) {
                    read_kernel<<<e->n_sm * 4, 256, 0, e->st>>>((const uint4*) (kc[i % NL] + (size_t) h * ctx * 256), n, sink);
                    read_kernel<<<e->n_sm * 4, 256, 0, e->st>>>((const uint4*) (vc[i % NL] + (size_t) h * ctx * 256), n, sink); }
                CK(cudaEventRecord(e1, e->st)); CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); if (r) t.push_back(ms * 1e3f / N);
            }
            std::sort(t.begin(), t.end()); rd_us = t[t.size() / 2];
        }
        const double lbytes = (double) L * 4 * 1024;
        printf("\n== L=%d (ctx %d, %d layer copies): %.1f MB per layer; 8 read kernels %.1f us = %.0f GB/s (%.0f%% of ceiling)\n", L, ctx, NL, lbytes / 1e6, rd_us, lbytes / rd_us / 1e3, 100 * lbytes / rd_us / 1e3 / ceil_gbs);
        for (auto& v : vars) {
            set_env(v.env); e->ctx = ctx; e->attn_setup(); clear_env(v.env); ensure_ybuf();
            for (int i = 0; i < NL; ++i) lab_fill(e, kc[i], vc[i], ctx, i);
            CK(cudaStreamSynchronize(e->st));
            const double vbytes = e->kv8 ? (double) L * 4 * 2 * 272 : lbytes, rd_eq = rd_us * vbytes / lbytes;   // bytes read; a read of them at the F16 read's rate
            for (int K : Kv) {
                const int pos = L - K;
                CK(cudaMemcpy(e->d_pos, &pos, 4, cudaMemcpyHostToDevice));
                std::vector<float> t; const int N = std::max(NL, 32 / NL * NL);
                for (int r = 0; r < reps + 1; ++r) {
                    CK(cudaEventRecord(e0, e->st));
                    for (int i = 0; i < N; ++i) { e->attn_split(kc[i % NL], vc[i % NL], K, e->d_pos, pos, false); e->prep_attn(K, false); }
                    CK(cudaEventRecord(e1, e->st)); CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); if (r) t.push_back(ms * 1e3f / N);
                }
                std::sort(t.begin(), t.end()); const double us = t[t.size() / 2];
                // split kernel alone
                std::vector<float> t2;
                for (int r = 0; r < reps + 1; ++r) {
                    CK(cudaEventRecord(e0, e->st));
                    for (int i = 0; i < N; ++i) e->attn_split(kc[i % NL], vc[i % NL], K, e->d_pos, pos, false);
                    CK(cudaEventRecord(e1, e->st)); CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); if (r) t2.push_back(ms * 1e3f / N);
                }
                std::sort(t2.begin(), t2.end()); const double us2 = t2[t2.size() / 2];
                printf("  %-10s K=%d  split+combine %8.1f us = %5.0f GB/s (%3.0f%% of read)   split alone %8.1f us (%3.0f%%)   [%s]\n", v.name.c_str(), K, us, vbytes / us / 1e3,
                       100 * rd_eq / us, us2, 100 * rd_eq / us2, e->attn_desc().c_str());
            }
            if (check) {
                // accuracy vs CPU (heads of kv head 0 and 3, last position of a K-token step) and narrow invariance vs K = 1
                const int pos0 = L - 8;
                auto run = [&](int K, int pos, std::vector<float>& outv) {      // combined attention output (gate applied) of the K tokens
                    CK(cudaMemcpy(e->d_pos, &pos, 4, cudaMemcpyHostToDevice));
                    e->attn_split(kc[0], vc[0], K, e->d_pos, pos, false); e->sync();
                    const int S = (pos + K + e->asp - 1) / e->asp;
                    std::vector<float> part((size_t) K * 24 * e->asmax * 256); std::vector<float2> ml((size_t) K * 24 * e->asmax);
                    CK(cudaMemcpy(part.data(), e->ybuf, part.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(ml.data(), e->aml, ml.size() * 8, cudaMemcpyDeviceToHost));
                    std::vector<float> g((size_t) K * D_INNER); CK(cudaMemcpy(g.data(), G, g.size() * 4, cudaMemcpyDeviceToHost));
                    outv.assign((size_t) K * D_INNER, 0.0f);
                    for (int k = 0; k < K; ++k) for (int h = 0; h < 24; ++h) {
                        const size_t r = ((size_t) k * 24 + h) * e->asmax; float M = -1e30f;
                        for (int q = 0; q < S; ++q) M = std::max(M, ml[r + q].x);
                        for (int d = 0; d < 256; ++d) {
                            float l = 0, o = 0;
                            for (int q = 0; q < S; ++q) { const float w = std::exp(ml[r + q].x - M); l += ml[r + q].y * w; o += part[(r + q) * 256 + d] * w; }
                            outv[(size_t) k * D_INNER + h * 256 + d] = o / l * g[(size_t) k * D_INNER + h * 256 + d];
                        }
                    }
                };
                std::vector<float> q8((size_t) 8 * D_INNER); CK(cudaMemcpy(q8.data(), Q, q8.size() * 4, cudaMemcpyDeviceToHost));
                std::vector<float> g8((size_t) 8 * D_INNER); CK(cudaMemcpy(g8.data(), G, g8.size() * 4, cudaMemcpyDeviceToHost));
                const std::vector<float> kh = lab_host(e, kc[0], ctx), vh = lab_host(e, vc[0], ctx);
                std::vector<float> o8; run(8, pos0, o8);
                double worst = 0, scale = 0;
                for (int h : { 0, 5, 18, 23 }) for (int k : { 0, 7 }) {
                    const float* qv = &q8[((size_t) k * 24 + h) * 256];
                    const float* kb = &kh[(size_t) (h / 6) * ctx * 256]; const float* vb = &vh[(size_t) (h / 6) * ctx * 256];
                    const int n = pos0 + k + 1; std::vector<double> sc(n); double m = -1e300, su = 0;
                    for (int t = 0; t < n; ++t) { double d = 0; for (int i = 0; i < 256; ++i) d += (double) qv[i] * kb[(size_t) t * 256 + i]; sc[t] = d / 16.0; m = std::max(m, sc[t]); }
                    for (int t = 0; t < n; ++t) { sc[t] = std::exp(sc[t] - m); su += sc[t]; }
                    std::vector<double> ref(256, 0.0);
                    for (int t = 0; t < n; ++t) for (int i = 0; i < 256; ++i) ref[i] += sc[t] / su * vb[(size_t) t * 256 + i];
                    for (int i = 0; i < 256; ++i) { ref[i] *= g8[(size_t) k * D_INNER + h * 256 + i]; scale = std::max(scale, std::fabs(ref[i]));
                        worst = std::max(worst, std::fabs(ref[i] - o8[(size_t) k * D_INNER + h * 256 + i])); }
                }
                // narrow invariance: token t of the 8-token step at pos0 against narrower steps covering the same token
                double inv = 0; int bad = 0;
                for (int K : { 1, 2, 3, 4, 5, 7 }) {
                    // Q rows of the K-token step at pos0 + t0: rows t0..t0+K-1 of the 8-token Q
                    for (int t0 = 0; t0 + K <= 8; t0 += K) {
                        std::vector<float> qs((size_t) K * D_INNER), gs((size_t) K * D_INNER);
                        CK(cudaMemcpy(Q, q8.data() + (size_t) t0 * D_INNER, qs.size() * 4, cudaMemcpyHostToDevice));
                        CK(cudaMemcpy(G, g8.data() + (size_t) t0 * D_INNER, gs.size() * 4, cudaMemcpyHostToDevice));
                        std::vector<float> ok; run(K, pos0 + t0, ok);
                        for (size_t i = 0; i < ok.size(); ++i) { const double d = std::fabs((double) ok[i] - o8[(size_t) t0 * D_INNER + i]); inv = std::max(inv, d); bad += d != 0; }
                    }
                    CK(cudaMemcpy(Q, q8.data(), q8.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(G, g8.data(), g8.size() * 4, cudaMemcpyHostToDevice));
                }
                printf("  %-10s check L=%d: max err / max|out| vs CPU %.1e; narrow invariance max diff %.3g (%d values differ)\n", v.name.c_str(), L, worst / scale, inv, bad);
            }
            e->attn_free();
        }
        for (int i = 0; i < NL; ++i) { CK(cudaFree(kc[i])); CK(cudaFree(vc[i])); }
    }
    // wide (prefill) attention: a prompt of N tokens in steps of KMAX tokens (every layer's attention of the prefill: NL copies cycled)
    for (int N : Wv) {
        const int ctx = N + 256;
        const size_t kvh = (size_t) 4 * ctx * 256, kvb = kvh * 2;
        const int NL = (int) std::max<size_t>(2, std::min<size_t>(16, (4 * l2 + 2 * kvb - 1) / (2 * kvb)));
        std::vector<half*> kc(NL), vc(NL);
        for (int i = 0; i < NL; ++i) { CK((cudaMalloc)((void**) &kc[i], kvb)); CK((cudaMalloc)((void**) &vc[i], kvb));
            lab_fill_h<<<1024, 256, 0, e->st>>>(kc[i], kvh, 11u + i, 1.5f); lab_fill_h<<<1024, 256, 0, e->st>>>(vc[i], kvh, 777u + i, 1.0f); }
        CK(cudaStreamSynchronize(e->st));
        printf("\n== wide: prefill of %d tokens in steps of %d (%d layer copies)\n", N, KMAX, NL);
        for (auto& v : vars) {
            set_env(v.env); e->ctx = ctx; e->attn_setup(); clear_env(v.env); ensure_ybuf();
            for (int i = 0; i < NL; ++i) lab_fill(e, kc[i], vc[i], ctx, i);
            CK(cudaStreamSynchronize(e->st));
            std::vector<double> per;                 // per step position, us
            double tot = 0;
            for (int pos = 0; pos < N; pos += KMAX) {
                std::vector<float> t;
                for (int r = 0; r < std::max(2, reps / 2) + 1; ++r) {
                    CK(cudaEventRecord(e0, e->st));
                    for (int i = 0; i < NL; ++i) e->attn(Q, G, kc[i], vc[i], pos, O, KMAX, 0);
                    CK(cudaEventRecord(e1, e->st)); CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); if (r) t.push_back(ms * 1e3f / NL);
                }
                std::sort(t.begin(), t.end()); per.push_back(t[t.size() / 2]); tot += per.back();
            }
            const double fl = 4.0 * 24 * 256 * ((double) N * N / 2);
            printf("  %-10s wide N=%d: %9.1f us per layer for the prompt (x16 layers = %.2f ms)  %.1f TFLOP/s;  step at pos 0 / N/2 / last: %.1f / %.1f / %.1f us\n",
                   v.name.c_str(), N, tot, tot * 16 / 1e3, fl / tot / 1e6, per[0], per[per.size() / 2], per.back());
            if (check) {                              // the last step (pos N - KMAX) of the last copy
                const int pos = N - KMAX, KWd = KMAX;
                std::vector<float> o((size_t) KWd * D_INNER); CK(cudaMemcpy(o.data(), O, o.size() * 4, cudaMemcpyDeviceToHost));
                std::vector<float> q((size_t) KWd * D_INNER), g((size_t) KWd * D_INNER);
                CK(cudaMemcpy(q.data(), Q, q.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(g.data(), G, g.size() * 4, cudaMemcpyDeviceToHost));
                const std::vector<float> kh = lab_host(e, kc[NL - 1], ctx), vh = lab_host(e, vc[NL - 1], ctx);
                double worst = 0, scale = 0; unsigned long long hs = 1469598103934665603ull;
                for (size_t i = 0; i < o.size(); ++i) { u32 b; memcpy(&b, &o[i], 4); hs = (hs ^ b) * 1099511628211ull; }
                for (int h : { 0, 7, 23 }) for (int k : { 0, 37, KWd / 2, KWd - 1 }) {
                    const float* qv = &q[((size_t) k * 24 + h) * 256];
                    const float* kb = &kh[(size_t) (h / 6) * ctx * 256]; const float* vb = &vh[(size_t) (h / 6) * ctx * 256];
                    const int n = pos + k + 1; std::vector<double> sc(n); double m = -1e300, su = 0;
                    for (int tt = 0; tt < n; ++tt) { double d = 0; for (int i = 0; i < 256; ++i) d += (double) qv[i] * kb[(size_t) tt * 256 + i]; sc[tt] = d / 16.0; m = std::max(m, sc[tt]); }
                    for (int tt = 0; tt < n; ++tt) { sc[tt] = std::exp(sc[tt] - m); su += sc[tt]; }
                    std::vector<double> ref(256, 0.0);
                    for (int tt = 0; tt < n; ++tt) for (int i = 0; i < 256; ++i) ref[i] += sc[tt] / su * vb[(size_t) tt * 256 + i];
                    for (int i = 0; i < 256; ++i) { ref[i] *= g[(size_t) k * D_INNER + h * 256 + i]; scale = std::max(scale, std::fabs(ref[i]));
                        worst = std::max(worst, std::fabs(ref[i] - o[(size_t) k * D_INNER + h * 256 + i])); }
                }
                printf("  %-10s wide check (last step): max err / max|out| vs CPU %.1e  output hash %016llx\n", v.name.c_str(), worst / scale, hs);
            }
            e->attn_free();
        }
        for (int i = 0; i < NL; ++i) { CK(cudaFree(kc[i])); CK(cudaFree(vc[i])); }
    }
    return 0;
}
