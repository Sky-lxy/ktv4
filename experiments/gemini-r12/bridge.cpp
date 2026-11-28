#include <ATen/ATen.h>
#include <torch/library.h>
#include <sys/mman.h>
#include <unistd.h>
#include <cerrno>
void decode(const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,at::Tensor,at::Tensor,int64_t,double);
at::Tensor bridge(const at::Tensor& hidden,const at::Tensor& w13,const at::Tensor& s13,const at::Tensor& w2,const at::Tensor& s2,at::Tensor input,at::Tensor output,at::Tensor act,at::Tensor half,at::Tensor dev,const at::Tensor& zero,int64_t start,double limit){
  input.copy_(hidden,false); // same stream, also fences the previous use of pinned host storage
  const auto width=output.numel();
  const auto slots=(input.numel()-width)/2;
  TORCH_CHECK(slots>=0 && slots<=64 && input.numel()==width+2*slots);
  const float* ids=input.data_ptr<float>()+width;
  bool local=false;
  for(int64_t slot=0;slot<slots;++slot){
    const auto expert=static_cast<int64_t>(ids[slot])-start;
    if(expert>=0 && expert<w13.size(0)){local=true;break;}
  }
  if(!local)return zero;
  decode(input,w13,s13,w2,s2,output,act,start,limit);
  half.copy_(output);dev.copy_(half,true);
  return dev;
}
int64_t advise(const at::Tensor& x){
  TORCH_CHECK(x.is_cpu() && x.is_contiguous());
  auto page=sysconf(_SC_PAGESIZE);auto ptr=(uintptr_t)x.data_ptr();
  auto lo=(ptr+page-1)/page*page,hi=(ptr+x.nbytes())/page*page;
  if(hi<=lo)return 0;
  TORCH_CHECK(madvise((void*)lo,hi-lo,MADV_HUGEPAGE)==0,"MADV_HUGEPAGE errno ",errno);
  return hi-lo;
}
TORCH_LIBRARY(r12,m){m.def("bridge(Tensor hidden,Tensor w13,Tensor s13,Tensor w2,Tensor s2,Tensor(a!) input,Tensor(b!) output,Tensor(c!) act,Tensor(d!) half,Tensor(e!) dev,Tensor(f) zero,int start,float limit)->Tensor(e|f)", &bridge);m.def("advise(Tensor x)->int",&advise);}

