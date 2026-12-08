// Exact radius-4 Hamming graph components by five disjoint bit blocks.
// Pigeonhole principle guarantees every qualifying pair shares a block.
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <vector>
struct UF {std::vector<uint32_t> p; explicit UF(size_t n):p(n){std::iota(p.begin(),p.end(),0);} uint32_t find(uint32_t x){while(p[x]!=x){p[x]=p[p[x]];x=p[x];}return x;} void join(uint32_t a,uint32_t b){a=find(a);b=find(b);if(a!=b)p[std::max(a,b)]=std::min(a,b);}};
int main(int argc,char**argv){
 if(argc!=3)return 2;std::ifstream in(argv[1],std::ios::binary|std::ios::ate);if(!in)return 3;auto bytes=in.tellg();if(bytes%8)return 4;in.seekg(0);
 std::vector<uint64_t> h(size_t(bytes)/8);in.read(reinterpret_cast<char*>(h.data()),bytes);UF uf(h.size());std::vector<uint32_t> order(h.size());std::iota(order.begin(),order.end(),0);
 const int widths[]={13,13,13,13,12};int shift=0;uint64_t compared=0,edges=0;
 for(int block=0;block<5;block++) {uint64_t mask=(uint64_t(1)<<widths[block])-1;auto key=[&](uint32_t i){return (h[i]>>shift)&mask;};
  std::sort(order.begin(),order.end(),[&](auto a,auto b){auto ka=key(a),kb=key(b);return ka==kb?a<b:ka<kb;});
  for(size_t first=0;first<order.size();){size_t end=first+1;while(end<order.size()&&key(order[end])==key(order[first]))end++;
   for(size_t a=first;a<end;a++)for(size_t b=a+1;b<end;b++){auto x=order[a],y=order[b];if(uf.find(x)==uf.find(y))continue;compared++;if(__builtin_popcountll(h[x]^h[y])<=4){uf.join(x,y);edges++;}}
   first=end;
  }
  std::cerr<<"block "<<block<<" compared "<<compared<<" linking_edges "<<edges<<std::endl;shift+=widths[block];
 }
 for(size_t i=0;i<uf.p.size();i++)uf.p[i]=uf.find(i);std::ofstream out(argv[2],std::ios::binary);out.write(reinterpret_cast<char*>(uf.p.data()),uf.p.size()*4);return out?0:5;
}
