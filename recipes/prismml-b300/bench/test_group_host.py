"""Run grouped address arithmetic and admission logic on the host.

Use integer offsets instead of device pointers. Stub launches in the host
driver, preserving its control flow, slot updates and output row selection.
"""
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def section(source, start, end):
    a = source.index(start)
    return source[a:source.index(end, a)]


def program():
    cu = (SRC / "engine.cu").read_text()
    pair = (SRC / "pair.hpp").read_text()
    att = (SRC / "pair_attention.hpp").read_text()
    batch = (SRC / "batch.hpp").read_text()
    fill = pair[pair.index("int prefill_group("):]
    fill = re.sub(r"<<<.*?>>>", "", fill)
    # Distinct strides make swapped offsets observable without GPU memory.
    src = r"""
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstring>
#include <vector>
struct int4 { int x,y,z,w; };
struct float4 { float x,y,z,w; };
constexpr int QKV=10240, GATE96=96, D_INNER=6144;
const int4 slots{127,0,65,9};
struct { int y,z; } blockIdx;
"""
    src += section(cu, "int prompt_slot(", "\n}") + "\n}\n"
    src += r"""
void recurrent(int z, bool reset) {
    constexpr bool Pair=true;
    int K=128;
    blockIdx.z=z;
    size_t qkv=0, g_raw=0, out=0, S_in=0, S_out=0;
"""
    src += section(cu[cu.index("void gdn_wide_kernel("):], "if constexpr (Pair)", "// block:")
    src += r"""
    int ids[]={127,0,65,9};
    assert(S_in==size_t(ids[z])*48*128*128 && S_out==S_in);
    assert(qkv==z*128*QKV && g_raw==z*128*96 && out==z*128*D_INNER);
    float4 data{1,2,3,4};
    auto Sr=&data;
    int L=1,i=0,sub=0;
"""
    src += section(cu, "const float4 v = Pair &&", ";") + ";\n"
    src += r"""
    assert(v.x==(reset?0:1) && v.y==(reset?0:2));
    assert(v.z==(reset?0:3) && v.w==(reset?0:4));
}
void attention(int row, bool kv8) {
    constexpr bool Pair=true;
    bool KV8=kv8, pair=true;
    int ctx=33280, pos=32768;
    size_t kc=0, vc=0;
    int4 posd=slots, ids=slots;
    size_t offset=size_t(row<128?127:0)*4*ctx*(kv8?136:256);
    int local=32768-(row>=128?128:0);
    blockIdx.y=row;
"""
    src += section(cu, "if constexpr (Pair) {\n        const bool second", " else if constexpr (Batch)")
    src += """
    assert(kc==offset && vc==offset && pos==local);
    blockIdx.y=row/16;
    kc=vc=0;
    pos=32768;
"""
    src += section(cu[cu.index("void attn_wide2_kernel("):], "if constexpr (Pair)", "constexpr bool STG")
    src += """
    assert(kc==offset && vc==offset && pos==local);
    blockIdx.y=row;
    pos=32768;
"""
    src += section(cu, "if (pair && blockIdx.y", ";") + ";\n"
    src += "assert(pos==local); int K=256;\n"
    src += section(cu, "const int width = Pair ?", ";") + "; assert(width==128);\n}\n"
    src += """
int attention_rows(int pair_count,int aw2_ver) {
"""
    src += section(att, "if (pair_count", "return serial_pair_attention") + "return 0;\n"
    src += (
        "return " + section(att, "pos, attn_out,", ", ids);").split(",")[-1] + ";\n}\n")
    src += "bool clear_state(bool group_conv,int pos){return "
    src += section(pair, "128, slots, group_conv", ");").split(",")[-1] + ";}\n"
    src += "int capacity_check(int capacity,int KMAX){std::vector<int> lengths;\n"
    src += section(batch, "if (capacity <", "const size_t conv") + "return 0;}\n"
    src += """
template<int KMAX> void tile(int z) {
    constexpr int TOK=16;
    blockIdx.z=z;
"""
    src += section(cu, "const int first = KMAX", ";") + ";\n"
    src += "assert(first==(KMAX==128?0:16*z));}\n"
    width = section(cu, "#ifdef TR_QUAD_PREFILL", "#endif") + "#endif\n"
    for flag, size in (("", 128), ("TR_PAIR_PREFILL", 256), ("TR_QUAD_PREFILL", 512)):
        if flag:
            src += "#define " + flag + "\n"
        src += "namespace w%d {\n" % size + width + "static_assert(KMAX==%d);}\n" % size
        if flag:
            src += "#undef " + flag + "\n"
    return src + STUB + fill + CASES


STUB = r"""
using ssq_t=int;
constexpr int D_MODEL=1, ctx=32768, n_vocab=100;
bool forced[128]={};
int masks=0;
void mask_bonsai_eog(int,int,unsigned bits){assert(bits==1);++masks;}
int kmax=512, pair_count=0, pair_slots[4]={-1,-1,-1,-1}, calls=0;
int am[4],am_host[4],rx=0,signs[1],out_norm,y_logits,st,cudaMemcpyDeviceToHost,cudaMemcpyDefault;
struct {int yrows;} out;
std::vector<int> lengths(128),pair_lengths;
#define CK(expr) expr
void cudaMemsetAsync(int *p,int v,size_t n,int){memset(p,v,n);}
void cudaMemcpyAsync(float *p,int q,size_t n,int,int){assert(n==n_vocab*sizeof(float)); *p=q;}
void cudaMemcpyAsync(int *p,int *q,size_t n,int,int){memcpy(p,q,n);}
void embed_upload(const int*,int,int){}
void step_body(int n,int,int mode){
    ++calls;
    assert(pair_count*128==n && mode==0);
    int ids[]={127,0,65,9};
    for(int i=0;i<pair_count;i++) assert(pair_slots[i]==ids[i]);
}
int prepared;
void prep(int,int row,int,int,int,int,int,int,int,void*,int){prepared=row;}
int slot(int s){assert(s==128);return 0;}
void lm_head(int,int row,int& logits){assert(row==prepared);logits=row;}
void argmax_kernel(int value,int,int,int *dst){*dst=value;}
int argmax_tok(int v){return v;}
void sync(){}
"""

CASES = r"""
int main() {
    for(int z=0;z<4;z++){
        recurrent(z,true);
        recurrent(z,false);
        tile<128>(z); tile<256>(z); tile<512>(z);
    }
    for(int r=0;r<256;r++){attention(r,true); attention(r,false);}
    for(int n:{2,4}){
        assert(attention_rows(n,2)==(n==2?256:0));
        assert(attention_rows(n,1)==0);
        assert(clear_state(true,0) && !clear_state(true,128) && !clear_state(false,0));
        assert(capacity_check(128,512)==0 && capacity_check(129,512)==-1);
        int ids[]={127,0,65,9}, tokens[512]={}, next[4]={};
        lengths.assign(128,ctx-127);
        pair_lengths=lengths;
        int before=calls;
        assert(prefill_group(tokens,ids,n,ctx-127,next)==-1);
        ids[n-1]=127;
        assert(prefill_group(tokens,ids,n,0,next)==-1);
        ids[n-1]=128;
        assert(prefill_group(tokens,ids,n,0,next)==-1);
        ids[n-1]=n==2?0:9;
        assert(prefill_group(tokens,ids,n,128,next)==-1);
        tokens[128*n-1]=n_vocab;
        assert(prefill_group(tokens,ids,n,0,next)==-1);
        tokens[128*n-1]=0;
        kmax=n*128-1;
        assert(prefill_group(tokens,ids,n,0,next)==-1);
        kmax=512;
        assert(before==calls && lengths==pair_lengths);
        for(int pos:{0,128,ctx-128}){
            if(pos==ctx-128) lengths.assign(128,pos);
            pair_lengths=lengths;
            auto old=lengths;
            forced[ids[1]]=true;
            masks=0;
            float scores[4*n_vocab]={};
            assert(prefill_group(tokens,ids,n,pos,pos?next:nullptr,pos?scores:nullptr)==0);
            if(pos) for(int i=0;i<n;i++) assert(scores[i*n_vocab]==128*i+127);
            assert(masks==(pos?1:0));
            forced[ids[1]]=false;
            ++before;
            assert(pair_count==0 && calls==before);
            for(int id:pair_slots) assert(id==-1);
            for(int s=0;s<128;s++){
                bool hit=std::find(ids,ids+n,s)!=ids+n;
                assert(lengths[s]==(hit?pos+128:old[s]));
                assert(pair_lengths[s]==(hit?0:old[s]));
            }
            if(pos) for(int i=0;i<n;i++) assert(next[i]==128*i+127);
        }
        pair_lengths.clear();
        assert(prefill_group(tokens,ids,n,0,nullptr)==0);
    }
}
"""


class GroupHost(unittest.TestCase):
    def test_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "test"
            for source in (ROOT / "bench/wide_offset.cpp", None):
                args = [str(source)] if source else ["-x", "c++", "-"]
                subprocess.run(["c++", "-std=c++17", *args, "-o", binary],
                               input=None if source else program(), text=True, check=True)
                subprocess.run([binary], cwd=tmp, check=True)
