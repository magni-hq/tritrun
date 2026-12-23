// nvcc -O3 --use_fast_math -std=c++17 -arch=sm_90 bench/batch_attention.cu -o check
// ./check [rows=8] [context=1024] [prompt_rows=1] [iterations=30] [distinct|staggered [live_tokens=context]]
// distinct checks exact-grid packing with varying histories and unique positions.
// staggered uses the same checks with prompt_rows=1 and positions eight tokens apart.
// Synthetic projections, no weights required. TR_KV8=0/1 selects the cache.
#include "../src/engine.cu"
#include <random>

#include "attention_inputs.hpp"

// Distinct, reproducible histories reveal wrong-slot and off-by-one reads.
// Q8 stores its half scales after all four heads in each slot.
__global__ void seed_history(half* data, size_t count, size_t stride, int ctx, bool q8, unsigned salt) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        unsigned x = unsigned(i) ^ salt;
        x ^= x >> 16;
        x *= 0x7feb352du;
        x ^= x >> 15;
        x *= 0x846ca68bu;
        x ^= x >> 16;
        if (!q8) data[i] = __float2half((int(x & 65535) - 32768) / 32768.f);
        else if (i % stride < size_t(4) * ctx * 128) {
            auto* bytes = reinterpret_cast<signed char*>(data);
            bytes[2*i] = int(x % 255) - 127;
            bytes[2*i+1] = int((x >> 16) % 255) - 127;
        } else data[i] = __float2half((128 + (x & 127)) / 32768.f);
    }
}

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
    const bool staggered = argc >= 6 && !strcmp(argv[5], "staggered");
    if (argc > 7 || (argc >= 6 && !staggered && strcmp(argv[5], "distinct"))) return 2;
    const bool distinct = argc >= 6;
    const int live = argc == 7 ? atoi(argv[6]) : ctx;
    if (live < K || live > ctx) return 2;
    if (K < 1 || K > KMAX || ctx < 256 || ctx % 32 || prompt < 1 || prompt > K || reps < 1) return 2;
    std::vector<int> slots(K), pos(K);
    const int users = K - prompt + 1;
    if (staggered) {
        if (prompt != 1 || !attention_staggered(K, live, slots.data(), pos.data())) return 2;
    } else {
        attention_inputs(K, live, prompt, distinct, slots.data(), pos.data());
    }
    Engine e;
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    e.ctx = ctx; e.n_sm = prop.multiProcessorCount; e.cc_major = prop.major;
    e.attn_setup();
    e.exact_grid = distinct;
    e.batch_max_len = distinct ? live : 0;
    e.L.resize(1);
    auto& y = e.L[0];
    y.A.cols = 128; y.A.yrows = 14336; // one input partition in both paths
    y.qnorm = y.knorm = upload(std::vector<float>(256, 1));
    e.signs[1] = upload(std::vector<float>(D_INNER, 1));
    int *ds = upload(slots), *dp = upload(pos);
    std::mt19937 rng(42);
    std::vector<float> input(K*y.A.yrows);
    for (float& x : input) x = std::uniform_real_distribution<float>(-1,1)(rng);
    e.ybuf = upload(input);
    const size_t stride = (size_t)4*ctx*(e.kv8 ? 136 : 256), count = users*stride;
    half *k = buffer<half>(count), *v = buffer<half>(count);
    half *kr = buffer<half>(count), *vr = buffer<half>(count);
    auto reset_history = [&] {
        seed_history<<<512,256>>>(k,count,stride,ctx,e.kv8,42);
        seed_history<<<512,256>>>(v,count,stride,ctx,e.kv8,73);
    };
    if (distinct) reset_history();
    else for (int i = 0; i < users; ++i) {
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
    const int splits = (live - 1) / e.asp + 1;
    auto clear_scratch = [&] {
        const size_t used = e.batch_attention_floats(K, live);
        CK(cudaMemset(scratch, 0, used*sizeof(float)));
        if (used < size) CK(cudaMemset(scratch+used, 0xa5, (size-used)*sizeof(float)));
    };
    clear_scratch();
    auto run = [&] { e.batch_attention(0,K,ds,dp,k,v,scratch,live); };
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
    if (distinct) {
        // Pack each reference as a single decode, independent of batched row indexing.
        auto* base = e.A; auto* scales = e.d8; auto* sums = e.sa;
        for (int r = 0; r < K; ++r) {
            e.A = base + r*D_INNER;
            e.d8 = scales + r*(D_INNER/32);
            e.sa = sums + r*(D_INNER/32);
            e.prep(3,out+r*D_INNER,D_INNER,D_INNER,0,0,e.signs[1],nullptr,0,nullptr,1);
        }
        e.A = base; e.d8 = scales; e.sa = sums;
    } else {
        e.prep(3,out,D_INNER,D_INNER,0,0,e.signs[1],nullptr,0,nullptr,K);
    }
    CK(cudaDeviceSynchronize());
    if (splits < e.asmax) {
        float* compact = buffer<float>(size);
        CK(cudaMemset(compact, 0xa5, size*sizeof(float)));
        attention_prefix(compact, ref, K, splits, e.asmax,
            [](float* dst, int dp, const float* src, int sp, int w, int h) {
                CK(cudaMemcpy2D(dst, dp*sizeof(float), src, sp*sizeof(float),
                                w*sizeof(float), h, cudaMemcpyDeviceToDevice));
            });
        ref = compact;
    }
    std::string fields = distinct ? "\"distinct\":true,\"exact_grid\":true," : "";
    if (staggered) fields += "\"staggered\":true,";
    if (argc == 7) fields += "\"live_tokens\":" + std::to_string(live) + ",";
    cudaEvent_t a,b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    for (int buffers = stock; buffers >= 1; --buffers) {
        e.as_nb = buffers;
        if (buffers != stock) {
            if (distinct) reset_history();
            CK(cudaMemset(actual,0,packed));
            CK(cudaMemset(scale,0,n/32*sizeof(float)));
            CK(cudaMemset(sum,0,n/32*sizeof(int)));
            clear_scratch();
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
            printf("{\"device\":\"%s\",\"rows\":%d,\"prompt_rows\":%d,\"ctx\":%d,\"kv8\":%d,"
                   "\"split\":%d,\"buffers\":%d,\"trial\":%d,%s\"exact\":true,\"us\":%.3f}\n",
                   prop.name,K,prompt,ctx,(int)e.kv8,e.asp,buffers,trial,
                   fields.c_str(), ms*1000/reps);
        }
        std::swap(e.A,actual); std::swap(e.d8,scale); std::swap(e.sa,sum);
    }
}
