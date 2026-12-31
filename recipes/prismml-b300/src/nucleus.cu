// One CUDA stream per sampler. Sort rows independently. Prefix sums in double
// preserve the small tail probabilities over the full Bonsai vocabulary.
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cmath>
#include <algorithm>
struct Params { double temp, top, minp, draw; int k, row; };
struct Workspace {
    cudaStream_t stream{};
    float *x{}, *sorted{};
    int *ids{}, *order{}, *offset{}, *out{};
    Params *params{};
    void *buffer{};
    size_t bytes{};
    int width{}, vocab{};
    ~Workspace(){
        cudaFree(x); cudaFree(sorted); cudaFree(ids); cudaFree(order);
        cudaFree(offset); cudaFree(out); cudaFree(params); cudaFree(buffer);
        if(stream) cudaStreamDestroy(stream);
    }
};
__global__ void init(int *ids,int *offset,int n,int vocab){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n*vocab) ids[i]=i%vocab;
    if(i<=n) offset[i]=i*vocab;
}
__device__ double weight(float value, float mx, Params p){
    float w=expf((value-mx)/float(p.temp));
    return w<p.minp ? 0.0 : double(w);
}
// Sum contiguous blocks of 1024 sorted scores in parallel.
__global__ void __launch_bounds__(1024) pick(const float *sorted,const int *order,int vocab,const Params *params,int *out){
    const int r=blockIdx.x, t=threadIdx.x;
    auto p=params[r];
    int limit=p.k>0 ? min(p.k,vocab) : vocab;
    auto x=sorted+p.row*vocab;
    __shared__ double sums[1024];
    double mass=0;
    for(int i=t*1024;i<min(limit,(t+1)*1024);i++) mass+=weight(x[i],x[0],p);
    sums[t]=mass;
    __syncthreads();
    if(t) return;
    int groups=(limit+1023)/1024;
    for(int j=1;j<groups;j++) sums[j]+=sums[j-1];
    double total=sums[groups-1];
    out[r]=-1;
    if(!(total>0) || !isfinite(total)) return;
    // Include the item that crosses the nucleus boundary, then draw once.
    for(int pass=0;pass<2;pass++){
        double target=(pass?p.draw:p.top)*total;
        if(pass && target>=total) target=nextafter(total,0.0);
        int g=0;
        while(g+1<groups && (pass?sums[g]<=target:sums[g]<target)) ++g;
        double base=g?sums[g-1]:0, local=0;
        for(int i=g*1024;i<min(limit,(g+1)*1024);i++){
            local+=weight(x[i],x[0],p);
            if(pass ? base+local>target : base+local>=target){
                if(pass) {out[r]=order[p.row*vocab+i];return;}
                total=base+local;
                break;
            }
        }
    }
}
#define TRY(x) do {cudaError_t err=(x); if(err!=cudaSuccess)return int(err);}while(0)
extern "C" void release_sampler(Workspace *w){delete w;}
extern "C" int create_sampler(Workspace **ptr,int n,int v){
    if(n<1 || n>128 || v<2 || v>1048576) return -1;
    Workspace *w=*ptr=new Workspace();
    w->width=n; w->vocab=v;
    TRY(cudaStreamCreateWithFlags(&w->stream,cudaStreamNonBlocking));
    TRY(cudaMalloc(&w->x,n*v*4)); TRY(cudaMalloc(&w->sorted,n*v*4));
    TRY(cudaMalloc(&w->ids,n*v*4)); TRY(cudaMalloc(&w->order,n*v*4));
    TRY(cudaMalloc(&w->offset,(n+1)*4)); TRY(cudaMalloc(&w->out,n*4));
    TRY(cudaMalloc(&w->params,n*sizeof(Params)));
    init<<<(n*v+255)/256,256,0,w->stream>>>(w->ids,w->offset,n,v);
    TRY(cudaGetLastError());
    TRY(cub::DeviceSegmentedRadixSort::SortPairsDescending(nullptr,w->bytes,w->x,w->sorted,w->ids,w->order,n*v,n,w->offset,w->offset+1,0,32,w->stream));
    TRY(cudaMalloc(&w->buffer,w->bytes));
    return 0;
}
// The sampler's own rows of logits, on the GPU. The engine writes them there, so serving never copies them to the host.
extern "C" float *sampler_rows(Workspace *w){return w->x;}
// Rows from the host, for checks against a CPU reference.
extern "C" int load_rows(Workspace *w,int n,int v,const float *x){
    if(n<1 || n>w->width || v!=w->vocab) return -1;
    TRY(cudaMemcpy(w->x,x,(size_t)n*v*4,cudaMemcpyHostToDevice));
    return 0;
}
// One draw per request. Request i reads row p[i].row.
extern "C" int draw_tokens(Workspace *w,int n,int v,const Params *p,int *out){
    if(n<1 || n>w->width || v!=w->vocab) return -1;
    int rows=0;
    for(int i=0;i<n;i++){
        if(p[i].row<0 || p[i].row>=w->width) return -1;
        rows=std::max(rows,p[i].row+1);
    }
    TRY(cudaMemcpyAsync(w->params,p,n*sizeof(Params),cudaMemcpyHostToDevice,w->stream));
    size_t bytes=w->bytes;
    TRY(cub::DeviceSegmentedRadixSort::SortPairsDescending(w->buffer,bytes,w->x,w->sorted,w->ids,w->order,rows*v,rows,w->offset,w->offset+1,0,32,w->stream));
    pick<<<n,1024,0,w->stream>>>(w->sorted,w->order,v,w->params,w->out);
    TRY(cudaGetLastError());
    TRY(cudaMemcpyAsync(out,w->out,n*4,cudaMemcpyDeviceToHost,w->stream));
    TRY(cudaStreamSynchronize(w->stream));
    return 0;
}
