"""CPU indexing probe for PR1. Uses a serial lane, not CUDA execution or host FFI."""

import os
import subprocess
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parent
repo = root.parent / "sglang"
header = "python/sglang/kernels/jit/csrc/kvcacheio/hisparse.cuh"
src = (Path(os.environ.get("HISPARSE_REPO", repo)) / header).read_text(encoding="utf-8")


def section(start, end):
    i = src.index(start)
    return src[i : src.index(end, i)]


cpp = r"""
#include <stdint.h>
#include <cassert>
#include <initializer_list>
#define __syncthreads_or(v) (v)
void atomicMin(int* p, int v){if(v<*p)*p=v;}
namespace tvm::ffi {
struct TensorView {
 uintptr_t start; int n,w,s,bits;
 void* data_ptr() const {return reinterpret_cast<void*>(start);}
 TensorView dtype() const {return *this;}
 int ndim() const {return 2;}
 int size(int i) const {return i?w:n;}
 int stride(int) const {return s;}
 int numel() const {return n*w;}
};
}
struct Error { void operator<<(const char*) {throw 1;} };
#define CHECK_HOST(cond) if(cond) {} else Error()
#include <stdio.h>
#include <stddef.h>
#define __device__
#define __global__
#define __shared__
#define __forceinline__ inline
#define __restrict__
#define __syncthreads() ((void)0)
#define __shfl_up_sync(mask,v,i) (v)
#define __shfl_sync(mask,v,i) (v)
#define __ballot_sync(mask,v) ((unsigned)(v))
constexpr int WARP_SIZE=1;
using BallotMask=unsigned;
struct Dim {int x;};
Dim blockIdx{0},threadIdx{0},blockDim{1};
alignas(8) char smem_raw[4096];
int min(int a,int b){return a<b?a:b;}
int popc_mask(unsigned m){return __builtin_popcount(m);}
int atomicCAS(int* p,int cmp,int v){int old=*p;if(old==cmp)*p=v;return old;}
template<bool A,bool B,typename... T> void copy_miss_item(T...) {}
"""
cpp += section("constexpr int32_t TOKEN_HIT", "#ifdef USE_ROCM")
cpp += section(
    "__device__ __forceinline__ int warp_inclusive_scan",
    "template <\n    int BLOCK_SIZE,\n    int NUM_TOP_K,\n    int HOT_BUFFER_SIZE,\n    bool IsMLA,\n    bool IsDsv4Layout,\n    int SPARSE_BLOCK_SIZE,\n    bool TopKIsBlocks,\n    bool RecordMissPlan,\n    bool SkipIO,\n    bool PassThroughDeviceLocs,\n    bool LateBoundHostBase>",
)
cpp += section(
    "template <typename ReqT>\n__global__ void commit_hisparse", "/// Apply a plan"
)
cpp += section("struct HiSparseRegion", "/// Plan logical misses")
cpp += r"""
using tvm::ffi::TensorView;
bool reference(TensorView a, TensorView b){
 for(int i=0;i<a.n;i++)for(int j=0;j<b.n;j++){
   auto x=a.start+i*a.s*(a.bits/8), y=b.start+j*b.s*(b.bits/8);
   if(a.w && b.w && x<y+b.w*(b.bits/8) && y<x+a.w*(a.bits/8))return true;
 }
 return false;
}
int main(){
 int tests=0;
 for(int x:{1,2,4,8})for(int y:{1,2,4,8})for(int w=0;w<=4;w++)
 for(int s:{0,1,3,4,6,9})for(int t:{0,1,2,4,7,11})for(int i=0;i<=64;i++){
  TensorView a{32,3,w,s,x*8},b{uintptr_t(i),4,2,t,y*8};
  bool expected=reference(a,b);
  assert(hisparse_overlaps(a,b)==expected && hisparse_overlaps(b,a)==expected);
  tests+=2;
 }
 printf("PASS %d mixed-width interval comparisons\n",tests);
 for(int outputs:{2,6}){
  TensorView v[13]; int pairs=0;
  for(int i=0;i<outputs;i++)for(int j=i+1;j<outputs+7;j++){
   for(int k=0;k<13;k++) v[k]={uintptr_t(64*k),1,4,4,32};
   v[j].start=v[i].start+12;
   try{
     if(outputs==2)check_hisparse_workspace({v[0],v[1]}, {v[2],v[3],v[4],v[5],v[6],v[7],v[8]});
     else check_hisparse_workspace({v[0],v[1],v[2],v[3],v[4],v[5]}, {v[6],v[7],v[8],v[9],v[10],v[11],v[12]});
     assert(false);
   }catch(int){pairs++;}
  }
  printf("PASS %d %s writable pairs\n",pairs,outputs==2?"commit":"plan");
 }

  int tags[]={0,1,2,3,-1},locs[]={10,11,12,13,14},rid=0,seq=8,n=1;
  int16_t lru[]={0,1,2,3},slots[4],guard[]={666,777,0,0,0,0,888};
  int16_t* next=guard+2;
  int out[4],dst[4],count;
  int64_t rows[4];
  bool success=true;
  auto plan=[&](const int* sel,int* target){
    load_cache_to_device_buffer_kernel<1,4,4,true,false,1,false,true,true,false,false,int,int,true>(
      sel,tags,nullptr,locs,nullptr,0,nullptr,nullptr,nullptr,nullptr,nullptr,
      out,&rid,&seq,lru,&n,5,0,4,4,4,1,0,rows,target,&count,4,slots,next);
  };
  auto block_plan=[&](const int* sel){
    load_cache_to_device_buffer_kernel<1,2,4,true,false,2,true,true,true,false,false,int,int,true>(
      sel,tags,nullptr,locs,nullptr,0,nullptr,nullptr,nullptr,nullptr,nullptr,
      out,&rid,&seq,lru,&n,5,0,4,2,4,1,0,rows,dst,&count,4,slots,next);
  };
  auto reset=[&](){
    for(int i=0;i<4;i++){tags[i]=i;lru[i]=i;}
    guard[0]=666; guard[1]=777; seq=8;
  };
  auto commit=[&](){
    commit_hisparse_swap_in_kernel(&rid,&n,&success,rows,slots,&count,next,tags,lru,5,4,4);
  };

  auto run=[&](const int* sel,int g){
    int before[4],expected[4],miss=0,ids[4]; bool hit[4]={};
    for(int i=0;i<4;i++){
      before[i]=tags[i];
      int id=ids[i]=sel[i/g]<0?-1:sel[i/g]*g+i%g;
      if(id<0 || id>=seq || id==seq-1)continue;
      bool found=false;
      for(int j=0;j<4;j++)if(tags[j]==id)hit[j]=found=true;
      for(int j=0;j<miss;j++)found |= expected[j]==id;
      if(!found)expected[miss++]=id;
    }
    if(g==1)plan(sel,dst);else block_plan(sel);
    assert(count==miss && guard[0]==666 && guard[1]==777 && guard[6]==888);
    int order[4],nh=0,k=0;
    for(int j=0;j<4;j++){
      assert(tags[j]==before[j]);
      if(!hit[lru[j]])order[k++]=lru[j];
    }
    assert(miss<=k);
    for(int j=0;j<miss;j++)assert(rows[j]==expected[j] && slots[j]==order[j] && dst[j]==locs[order[j]]);
    for(int j=miss;j<k;j++)assert(next[nh++]==order[j]);
    for(int j=0;j<miss;j++)assert(next[nh++]==order[j]);
    for(int j=0;j<4;j++)if(hit[lru[j]])assert(next[nh++]==lru[j]);
    commit();
    for(int i=0;i<4;i++){
      int id=ids[i];
      if(id<0 || id>=seq)assert(out[i]==-1);
      else if(id==seq-1)assert(out[i]==14);
      else assert(out[i]>=10 && out[i]<14 && tags[out[i]-10]==id);
      for(int j=0;j<i;j++)assert(tags[i]!=tags[j]);
    }
    seq++;
  };
  int cases=0;
  for(int i=0;i<14641;i++){
    int sel[4],follow[]={4,0,1,2};
    int values[]={-1,0,1,2,3,4,5,6,7,12,13};
    for(int j=0,v=i;j<4;j++,v/=11)sel[j]=values[v%11];
    reset();seq=14;run(sel,1);run(follow,1);cases++;
  }
  for(int i=-1;i<=9;i++)for(int j=-1;j<=9;j++){
    int sel[]={i,j},follow[]={2,0};
    reset();run(sel,2);run(follow,2);cases++;
  }
  printf("PASS %d two-step selections (serial CPU emulation)\n",cases);
}
"""
compiler = [os.environ.get("CXX", "c++")]
if os.name == "nt":
    compiler = [root / ".compiler/ziglang/zig.exe", "c++"]
    os.environ.update(
        ZIG_LOCAL_CACHE_DIR=str(root / ".zig-cache-local"),
        ZIG_GLOBAL_CACHE_DIR=str(root / ".zig-cache"),
    )
with tempfile.TemporaryDirectory(dir=root) as d:
    exe = Path(d) / "probe.exe"
    path = Path(d) / "probe.cc"
    loop = "for (int i = tid; i < NUM_TOP_K_TOKENS; i += BLOCK_SIZE)"
    i = cpp.index(loop, cpp.index("// Insert top-k tokens"))
    for direction in ["forward", "reverse"]:
        print("Insertion order", direction, flush=True)
        if direction == "reverse":
            cpp = cpp[:i] + cpp[i:].replace(
                loop, "for (int i = NUM_TOP_K_TOKENS-1; i >= 0; --i)", 1
            )
        path.write_text(cpp, encoding="utf-8")
        subprocess.run([*compiler, "-std=c++20", path, "-o", exe], check=True)
        subprocess.run([exe], check=True)
