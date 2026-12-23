// nvcc -O3 --use_fast_math -std=c++17 -arch=sm_90 bench/batch_attention.cu -o check
// ./check [rows=8] [context=1024] [prompt_rows=1] [iterations=30]
// -DTR_ATTN_TAIL selects one long history (optional fifth argument = row).
// Set TR_TAIL_BASE=1 for the same positions with a rectangular grid.
// Synthetic projections, no weights required. TR_KV8=0/1 selects the cache.
#include "../src/engine.cu"
#include <random>

template<class T> T* buffer(size_t n) {
    T* p;
    CK((cudaMalloc)((void**)&p, n * sizeof(T)));
    CK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}
template<class T> T* upload(const std::vector<T>& v) {
    T* p = buffer<T>(v.size());
    CK(cudaMemcpy(p, v.data(), v.size()*sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
template<class T> void equal_bytes(const char* name, T* x, T* y, size_t n) {
    const size_t chunk = 1 << 20;
    std::vector<unsigned char> a(chunk), b(chunk);
    for (size_t i = 0; i < n*sizeof(T); i += chunk) {
        size_t count = std::min(chunk, n*sizeof(T)-i);
        CK(cudaMemcpy(a.data(), (char*)x+i, count, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b.data(), (char*)y+i, count, cudaMemcpyDeviceToHost));
        if (memcmp(a.data(), b.data(), count)) {
            size_t j = 0;
            while (a[j] == b[j]) ++j;
            fprintf(stderr, "%s mismatch at byte %zu (%u vs %u)\n", name, i+j, a[j], b[j]);
            exit(1);
        }
    }
}
int main(int argc, char** argv) {
    int K = argc > 1 ? atoi(argv[1]) : 8, ctx = argc > 2 ? atoi(argv[2]) : 1024;
    int prompt = argc > 3 ? atoi(argv[3]) : 1, reps = argc > 4 ? atoi(argv[4]) : 30;
    if (K < 1 || K > KMAX || ctx < 256 || ctx % 32 || prompt < 1 || prompt > K || reps < 1) return 2;
    Engine e;
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    e.ctx = ctx; e.n_sm = prop.multiProcessorCount; e.cc_major = prop.major;
    e.attn_setup();
    e.L.resize(1);
    auto& y = e.L[0];
    y.A.cols = 128; y.A.yrows = 14336; // one input partition in both paths
    y.qnorm = y.knorm = upload(std::vector<float>(256, 1));
    e.signs[1] = upload(std::vector<float>(D_INNER, 1));
    std::vector<int> slots(K), pos(K);
    const int users = K - prompt + 1;
    const int edges[] = {0, 1, 31, 32, 33, 127, 255};
    for (int r = 0; r < K; ++r) {
        slots[r] = std::max(0, users-1-r);
        pos[r] = r >= users-1 ? ctx-K+r : (K == 8 && r < 7 ? edges[r] : ctx-1-r);
    }
#ifdef TR_ATTN_TAIL
    // A long history among short decoders, in an arbitrary slot order.
    if (prompt != 1) return 2;
    int longest = argc > 5 ? atoi(argv[5]) : K/2;
    if (longest < 0 || longest >= K) return 2;
    for (int r = 0; r < K; ++r) pos[r] = r == longest ? ctx-1 : (17*r) % (ctx/8);
    const bool base = getenv("TR_TAIL_BASE") && atoi(getenv("TR_TAIL_BASE"));
    if (!base)
        e.tail = attention_tail(pos.data(), K, e.asp);
    fprintf(stderr, "longest=%d height=%d extra=%d\n", longest, e.tail.height, e.tail.extra);
#endif
    int *ds = upload(slots), *dp = upload(pos);
    std::mt19937 rng(42);
    std::vector<float> input(K*y.A.yrows);
    for (float& x : input) x = std::uniform_real_distribution<float>(-1,1)(rng);
    e.ybuf = upload(input);
    const size_t stride = (size_t)4*ctx*(e.kv8 ? 136 : 256), count = users*stride;
    half *k = buffer<half>(count), *v = buffer<half>(count);
    half *kr = buffer<half>(count), *vr = buffer<half>(count);
    // Different finite histories per slot. Keep inactive rows unchanged.
    for (int i = 0; i < users; ++i) {
        CK(cudaMemset(k+i*stride, 32+i%17, stride*2));
        CK(cudaMemset(v+i*stride, 37+i%19, stride*2));
    }
    CK(cudaMemcpy(kr,k,count*2,cudaMemcpyDeviceToDevice));
    CK(cudaMemcpy(vr,v,count*2,cudaMemcpyDeviceToDevice));
    const size_t n = K*D_INNER, size = e.batch_attention_floats(K,ctx);
    const size_t packed = KMAX*(D_INNER/128)*35*4;
    e.Q = buffer<float>(n); e.gate = buffer<float>(n);
    e.A = buffer<signed char>(packed); e.d8 = buffer<float>(n/32); e.sa = buffer<int>(n/32);
    float *scratch = buffer<float>(size), *ref = buffer<float>(size);
    auto run = [&] { e.batch_attention(0,K,ds,dp,k,v,scratch,ctx); };
    const int stock = e.as_nb;
    run();
    CK(cudaDeviceSynchronize());
    auto *actual = e.A; auto *scale = e.d8; auto *sum = e.sa;
    e.A = buffer<signed char>(packed); e.d8 = buffer<float>(n/32); e.sa = buffer<int>(n/32);
    float2* ml = (float2*)(ref+n*e.asmax);
    auto* out = buffer<float>(n);
    for (int r = 0; r < K; ++r) {
        half *ki = kr+slots[r]*stride, *vi = vr+slots[r]*stride;
        auto *part = ref+r*D_INNER*e.asmax;
        auto *stats = ml+r*24*e.asmax;
        attn_prep_kernel<1><<<32,256>>>(e.ybuf+r*y.A.yrows,1,y.A.yrows,y.qnorm,y.knorm,
            e.Q,e.gate,ki,vi,ctx,pos[r],e.rope_base,0,nullptr,1<<30,e.kv8);
        e.attn_split(ki,vi,1,nullptr,pos[r],false,e.Q,part,stats);
        attn_split_combine<<<24,256>>>(part,stats,e.gate,out+r*D_INNER,nullptr,pos[r],e.asp,e.asmax);
    }
    e.prep(3,out,D_INNER,D_INNER,0,0,e.signs[1],nullptr,0,nullptr,K);
    CK(cudaDeviceSynchronize());
    cudaEvent_t a,b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    for (int buffers = stock; buffers >= 1; --buffers) {
        e.as_nb = buffers;
        if (buffers != stock) {
            CK(cudaMemset(actual,0,packed));
            CK(cudaMemset(scale,0,n/32*sizeof(float)));
            CK(cudaMemset(sum,0,n/32*sizeof(int)));
            CK(cudaMemset(scratch,0,size*sizeof(float)));
            std::swap(e.A,actual); std::swap(e.d8,scale); std::swap(e.sa,sum);
            run();
            std::swap(e.A,actual); std::swap(e.d8,scale); std::swap(e.sa,sum);
            CK(cudaDeviceSynchronize());
        }
        equal_bytes("K", k,kr,count); equal_bytes("V", v,vr,count);
        equal_bytes("split values and statistics",scratch,ref,size);
        equal_bytes("activation",actual,e.A,packed);
        equal_bytes("scales",scale,e.d8,n/32); equal_bytes("sums",sum,e.sa,n/32);
        std::swap(e.A,actual); std::swap(e.d8,scale); std::swap(e.sa,sum);
        for (int i=0;i<5;++i) run();
        for (int trial=0;trial<5;++trial) {
            CK(cudaEventRecord(a));
            for (int i=0;i<reps;++i) run();
            CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
            float ms;
            CK(cudaEventElapsedTime(&ms,a,b));
#ifdef TR_ATTN_TAIL
            printf("{\"longest\":%d,\"baseline\":%s,\"extra_planes\":%d,", longest, base ? "true" : "false", e.tail.extra);
#else
            printf("{");
#endif
            printf("\"device\":\"%s\",\"rows\":%d,\"prompt_rows\":%d,\"ctx\":%d,\"kv8\":%d,"
                   "\"split\":%d,\"buffers\":%d,\"trial\":%d,\"exact\":true,\"us\":%.3f}\n",
                   prop.name,K,prompt,ctx,(int)e.kv8,e.asp,buffers,trial,ms*1000/reps);
        }
        std::swap(e.A,actual); std::swap(e.d8,scale); std::swap(e.sa,sum);
    }
}
