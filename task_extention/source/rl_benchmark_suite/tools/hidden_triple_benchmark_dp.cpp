// Exact uniform Hidden Triple benchmark, n=5 and n=7.
// Build: g++ -O3 -std=c++17 hidden_triple_benchmark_dp.cpp -o ht_dp
// Run: ./ht_dp
// s: bitmask of unqueried edges. count[s]: triangles contained in s.
// a[s]: minimum sum of remaining costs over triangles consistent with all-negative history.
// f[s]: minimum sum of remaining costs for fixed order over all original triples,
//       counting only triples not yet completed by queried edges.
// A first hit with c candidate third vertices requires total c*(c+3)/2
// additional queries across those candidates (r+1 for r=1,...,c).
#include <iostream>
#include <vector>
#include <array>
#include <algorithm>
#include <cstdint>
using namespace std;
void solve(int n){
 int id[7][7]={},m=0;for(int i=0;i<n;i++)for(int j=i+1;j<n;j++)id[i][j]=id[j][i]=m++;
 vector<int> ts; vector<vector<int>> te(m);
 for(int i=0;i<n;i++)for(int j=i+1;j<n;j++)for(int k=j+1;k<n;k++){
 int mask=(1<<id[i][j])|(1<<id[i][k])|(1<<id[j][k]);ts.push_back(mask);for(int e:{id[i][j],id[i][k],id[j][k]})te[e].push_back(mask);}
 int all=(1<<m)-1,N=ts.size();vector<uint8_t> count(all+1); vector<int> a(all+1),f(all+1);vector<int> choice(all+1,-1);
 for(int s=1;s<=all;s++){
 for(int t:ts)count[s]+=(s&t)==t;
 int best=100000,fb=100000;
 for(int r=s;r;r&=r-1){int e=__builtin_ctz((unsigned)r),u=s^(1<<e);int c=count[s]-count[u];
 if(c){int v=count[s]+a[u]+c*(c+3)/2;if(v<best){best=v;choice[s]=e;}}
 fb=min(fb,f[u]);
 }
 a[s]=count[s]?best:0;
 f[s]=N-count[all^s]+fb;
 }
 cout<<n<<" adaptive sum="<<a[all]<<" over "<<N<<" fixed sum="<<f[all]<<" over "<<N<<"\n";
}
int main(){solve(5);solve(7);}
