// Exact joint WL refinement on two small uniformly labelled simple graphs.
// A colour is an interned full signature. Ordered pairs are not sorted vertex pairs.
#include "modern.hpp"
#include <algorithm>
#include <array>
#include <iostream>
#include <map>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using Vec = std::vector<int>;
using Graph = std::vector<Vec>;
using Dict = std::map<Vec, int>;
struct State { Vec vertex, pair; };

int read_int(int lo, int hi) { return decimal::integer(std::cin, lo, hi); }
Graph read_graph() {
    const int n = read_int(1,32), m = read_int(0,n*(n-1)/2);
    Graph adj(n,Vec(n));
    for (int e=0; e<m; ++e) {
        const int u=read_int(0,n-1), v=read_int(0,n-1);
        if (u==v || adj[u][v]) throw std::invalid_argument("loop or repeated edge");
        adj[u][v] = adj[v][u] = 1;
    }
    return adj;
}
State init(const Graph& a) {
    const int n = static_cast<int>(a.size());
    State x{Vec(n),Vec(n*n)};
    for (int i=0;i<n;++i)
        for (int j=0;j<n;++j) x.pair[i*n+j] = i==j ? 0 : (a[i][j] ? 1 : 2);
    return x;
}
int intern(Dict& d, Vec key) {
    return d.try_emplace(std::move(key),static_cast<int>(d.size())).first->second;
}
State step(const Graph& a, const State& x, Dict& local, Dict& pairs) {
    const int n = static_cast<int>(a.size());
    State out{Vec(n),Vec(n*n)};
    for (int i=0;i<n;++i) {
        Vec key{x.vertex[i]};
        for (int j=0;j<n;++j) if(a[i][j]) key.push_back(x.vertex[j]);
        // The old centre colour stays at the head, including for isolated vertices.
        std::ranges::sort(std::span{key}.subspan(1));
        out.vertex[i]=intern(local,std::move(key));
    }
    for (int i=0;i<n;++i) for (int j=0;j<n;++j) {
        std::vector<std::array<int,2>> joint;
        joint.reserve(n);
        for (int w=0;w<n;++w) joint.push_back({x.pair[w*n+j],x.pair[i*n+w]});
        std::ranges::sort(joint);
        Vec key{x.pair[i*n+j]}; key.reserve(1+2*n);
        for (auto const& entry:joint) key.insert(key.end(),entry.begin(),entry.end());
        out.pair[i*n+j]=intern(pairs,std::move(key));
    }
    return out;
}
bool same_histogram(Vec a,Vec b) {
    std::ranges::sort(a); std::ranges::sort(b); return a==b;
}
} // namespace

int main() {
    try {
        const int L=read_int(0,12);
        const auto a=read_graph(), b=read_graph();
        decimal::require_end(std::cin);
        auto x=init(a), y=init(b);
        for (int t=0;;++t) {
            std::cout<<t<<' '<<same_histogram(x.vertex,y.vertex)<<' '<<same_histogram(x.pair,y.pair)<<'\n';
            if (t==L) break;
            Dict local,pairs; // shared between graphs; fresh each round
            x=step(a,x,local,pairs);
            y=step(b,y,local,pairs);
        }
        return 0;
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 2; }
}
