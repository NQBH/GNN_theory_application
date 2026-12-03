// Exact finite-panel L-infinity minimax fitting with a K-Lipschitz decoder.
// Input: n p q, n integer labels, n*n integer pseudodistances, K=p/q.
// Output: radius, zero-based lower-bound witness indices, a feasible fitted vector.
// The input box bounds every scaled intermediate by 6*10^12, within int64_t.
#include "modern.hpp"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using W=limits_check::word;
constexpr W cap=1'000'000;
W integer(W lo, W hi) { return decimal::integer(std::cin, lo, hi); }
void fraction(W a, W b) {
    const W g=std::gcd(a,b);
    std::cout<<a/g<<'/'<<b/g;
}
}
int main() {
    try {
        const int n=static_cast<int>(integer(1,64));
        const W p=integer(0,cap), q=integer(1,cap);
        std::vector<W> y(n);
        for (auto& t:y) t=integer(-cap,cap);
        std::vector<std::vector<W>> d(n,std::vector<W>(n));
        for (auto& row:d) for (auto& t:row) t=integer(0,cap);
        decimal::require_end(std::cin);
        for (int i=0;i<n;++i) for (int j=0;j<n;++j) {
            if (d[i][i]!=0 || d[i][j]!=d[j][i]) throw std::invalid_argument("diagonal/symmetry mismatch");
            for (int k=0;k<n;++k)
                if (d[i][j]>d[i][k]+d[k][j]) throw std::invalid_argument("triangle inequality violated");
        }
        W deficit=0; int a=0,b=0;
        for(int i=0;i<n;++i) for(int j=i+1;j<n;++j) {
            const W need=q*std::abs(y[i]-y[j])-p*d[i][j];
            if (need>deficit) { deficit=need; a=i; b=j; }
        }
        std::cout<<"radius "; fraction(deficit,2*q);
        std::cout<<"\nwitness "<<a<<' '<<b<<"\nfit";
        for(int i=0;i<n;++i) {
            // Lower envelope max_j (y_j-r-K*d_ij); use common denominator 2q.
            W value=2*q*y[i]-deficit;
            for(int j=0;j<n;++j) value=std::max(value,2*q*y[j]-deficit-2*p*d[i][j]);
            std::cout<<' '; fraction(value,2*q);
        }
        std::cout<<'\n';
        return 0;
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 2; }
}
