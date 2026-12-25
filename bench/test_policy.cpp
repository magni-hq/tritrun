#include "../src/draft_policy.hpp"
#include <cassert>
int main() {
    tritrun::History<64> h[8];
    h[0].tokens[11]=4;
    h[0].seconds[11]=0.1;
    h[0].rounds[11]=1;
    h[0].decay(.25);
    assert(h[0].tokens[11]==1 && h[0].seconds[11]==.025 && h[0].rounds[11]==.25);
    assert(h[7].tokens[11]==0 && h[0].tokens[10]==0);
    for(int d=0;d<=7;++d) for(int n=1;n<=200;++n) {
        int k=tritrun::tail(d,n,true);
        assert(k>=0 && k<=d && k+1<=n);
        assert(k==d || k+1==n);
        assert(tritrun::tail(d,n,false)==(d && n==1 ? 1 : k));
    }
}
