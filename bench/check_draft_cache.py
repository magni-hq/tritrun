"""Exercise production draft cache allocation and addressing without CUDA."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
h = (root / "src/batch_mtp.hpp").read_text()
kv=next(x for x in (root / 'src/engine.cu').read_text().splitlines() if 'size_t kv_bytes(' in x)
p=h[h.index('const size_t off = slots[i]'):h.index('\n    }',h.index('const size_t off = slots[i]'))]
p=p.replace('attn_prep_kernel<1><<<32, 256, 0, st>>>','prep')
src=r'''
#include <vector>
#include <cassert>
#include <cstring>
#include <cstdlib>
#include <cstdio>
using half=short;
#define CK(x) assert((x)==0)
#define AD_SMEM8(n,b) (n*b)
constexpr int QKV=10240,D_MODEL=5120,D_INNER=6144,D_FF=17408,cudaSuccess=0,cudaFuncAttributeMaxDynamicSharedMemorySize=0;
template<int a,int b,bool c> constexpr int attn_dec_kernel=b;
struct E{
 struct {bool ok=true;half *kc=nullptr,*vc=nullptr; int qnorm,knorm,Q,gateb;}mtp{};
 struct Layer{bool recr;};
 std::vector<Layer> batch_layers{{true},{false}};
 std::vector<int> lengths;
 int as_nb=1,as_ver=2,ctx,st=0,rope_base=0,attr=0;
 bool mtp_part=true,kv8=false,want;
 size_t dev_bytes=0,stride=0;
 int cudaFuncSetAttribute(int b,int,int a){assert(b==as_nb&&b==a);attr++;return 0;}
 int cudaMalloc(float** p,size_t n){*p=new float[n/4];return 0;}
 int cudaGetLastError(){return 0;}
 int cudaMemsetAsync(float*,int,size_t n,int){assert(n==2*stride*lengths.size());return 0;}
''' +kv+'\n'+h[:h.index('void pair_copy')]+r'''
 int slot,calls=0;
 void check(half*k,half*v,bool mode){
    assert(mode==want && k==pair_k+slot*stride/2 && v==pair_v+slot*stride/2);
    k[stride/2-1]=slot; v[stride/2-1]=slot+1; calls++;
 }
 void mtp_catchup(const float*,const int*,int,int,const unsigned char*,bool mode){check(mtp.kc,mtp.vc,mode);}
 void prep(float*,int,int,int,int,int,int,half*k,half*v,int,int,int,int,void*,int,int mode){check(k,v,mode);}
 void attn(int,int,half*k,half*v,int,float*,int,int,void*,bool,bool mode){check(k,v,mode);}
 void test(int n,int c,bool q,bool f,int nb){
   ctx=c; kv8=q; want=q||f;as_nb=nb;lengths.resize(n);stride=size_t(c)*(want?1088:2048);
   setenv("TR_BATCH_DRAFT_KV8",f?"1":"0",1);
   if(f&&!q){as_ver=1;assert(pair_init()==-1&&!dev_bytes);as_ver=2;mtp_part=false;assert(pair_init()==-1&&!dev_bytes);mtp_part=true;}
   assert(pair_init()==0&&pair_init()==0&&attr==int(f&&!q));
   assert(kv_bytes()==size_t(c)*(q?1088:2048));
   assert(pair_v==pair_k+n*stride/2 && (half*)pair_hidden==pair_v+n*stride/2);
   assert(dev_bytes==2*n*stride+4*(n*D_MODEL+4*(5*D_MODEL+14336+D_INNER+3*D_FF)+6*(conv_words+state_words)));
   auto&m=mtp;int i=0,slots[1],pos[]={ctx-1};float yq[1],a[1];
   for(slot=n-1;slot>=0;--slot){
      slots[0]=slot;pair_fill(slot,nullptr,nullptr,1,ctx-1);assert(!m.kc&&!m.vc);
''' +p+r'''
   }
   assert(calls==3*n);delete[] reinterpret_cast<float*>(pair_k);
 }
};
int main(){for(int n:{1,8,32,64,128})for(int nb:{1,2})for(bool q:{true,false})for(bool f:{true,false})E{}.test(n,n==1?33024:17,q,f,nb);
puts("40 layouts: 5592 reverse slot accesses passed");}
'''
with tempfile.TemporaryDirectory() as tmp:
    Path(tmp, "host.cpp").write_text(src)
    subprocess.run(["g++", "-std=c++17", "-no-pie", "-fsanitize=address,undefined",
                    "-fno-sanitize-recover=all", "host.cpp", "-o", "host"], cwd=tmp, check=True)
    subprocess.run(["./host"], cwd=tmp, check=True)
