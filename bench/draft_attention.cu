// nvcc -O3 --use_fast_math -std=c++17 -arch=sm_90 bench/draft_attention.cu -o draft
// ./draft [streams=4] [context=1024] [short_history=0]
#include "../src/engine.cu"
#include <random>
#include "attention_check.hpp"

int main(int argc, char** argv) {
    int B = argc > 1 ? atoi(argv[1]) : 4, ctx = argc > 2 ? atoi(argv[2]) : 1024;
    bool mixed = argc > 3 && atoi(argv[3]);
    if (B < 2 || B > Engine::pair_width || ctx < 256 || ctx % 32) return 2;
    Engine e;
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    e.ctx = ctx; e.n_sm = prop.multiProcessorCount; e.cc_major = prop.major;
    e.attn_setup();
    if (e.as_ver != 2) return 2;
    const int slots[] = {3, 0, 4, 2};
    const int pos[] = {ctx-2, mixed ? 1 : ctx-17, mixed ? 31 : ctx-33, mixed ? 128 : ctx-65};
    auto& m = e.mtp;
    m.qnorm = m.knorm = upload(std::vector<float>(256, 1));
    m.Q = buffer<float>(D_INNER); m.gateb = buffer<float>(D_INNER);
    e.Q = buffer<float>(B*D_INNER); e.gate = buffer<float>(B*D_INNER);
    e.batch_slots = buffer<int>(B); e.batch_pos = buffer<int>(B);
    e.mtp_part = buffer<float>(D_INNER*e.asmax); e.mtp_ml = buffer<float2>(24*e.asmax);
    e.batch_scratch = buffer<float>(e.batch_attention_floats(B,ctx));
    std::mt19937 rng(42);
    std::vector<float> input(B*14336);
    for (float& x : input) x = std::uniform_real_distribution<float>(-1,1)(rng);
    auto yq = upload(input);
    const size_t stride = e.kv_bytes()/sizeof(half), count = 5*stride;
    half *k[2], *v[2];
    float *out[2];
    for (int g = 0; g < 2; ++g) {
        k[g] = buffer<half>(count); v[g] = buffer<half>(count);
        out[g] = buffer<float>(B*D_INNER);
        for (int s = 0; s < 5; ++s) {
            CK(cudaMemset(k[g]+s*stride, 32+s, stride*2));
            CK(cudaMemset(v[g]+s*stride, 40+s, stride*2));
        }
    }
    auto run = [&](int g) {
        e.pair_k = k[g]; e.pair_v = v[g];
        e.pair_attention(B,slots,pos,yq,out[g],g);
    };
    run(0); run(1);
    CK(cudaDeviceSynchronize());
    equal_bytes("key",k[0],k[1],count);
    equal_bytes("value",v[0],v[1],count);
    equal_bytes("float",out[0],out[1],B*D_INNER);
    std::vector<float> values(B*D_INNER);
    CK(cudaMemcpy(values.data(),out[0],values.size()*sizeof(float),cudaMemcpyDeviceToHost));
    for (float x : values) if (!std::isfinite(x)) return 3;
    cudaEvent_t start, stop;
    CK(cudaEventCreate(&start)); CK(cudaEventCreate(&stop));
    for (int g : {0,1,1,0}) {
        for (int i=0; i<5; ++i) run(g);
        CK(cudaEventRecord(start,e.st));
        for (int i=0; i<50; ++i) run(g);
        CK(cudaEventRecord(stop,e.st)); CK(cudaEventSynchronize(stop));
        float ms;
        CK(cudaEventElapsedTime(&ms,start,stop));
        printf("{\"users\":%d,\"ctx\":%d,\"kv8\":%d,\"mixed\":%d,\"grouped\":%d,\"us\":%.6f}\n",
               B,ctx,int(e.kv8),int(mixed),g,ms*20);
    }
}
