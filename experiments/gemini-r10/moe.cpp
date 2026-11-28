#include <ATen/ATen.h>
#include <ATen/ops/_weight_int8pack_mm.h>
#include <torch/library.h>
#include <algorithm>
#include <cmath>
void decode(const at::Tensor& packed,const at::Tensor& w13,const at::Tensor& s13,const at::Tensor& w2,const at::Tensor& s2,at::Tensor output,at::Tensor act,int64_t start,double limit){
  const int64_t h=output.numel(), d=act.numel(), n=(packed.numel()-h)/2;
  TORCH_CHECK(packed.device().is_cpu() && packed.is_contiguous() && packed.scalar_type()==at::kFloat && n<=64 && n>=0 && packed.numel()==h+2*n);
  auto p=packed.data_ptr<float>(); auto dst=output.data_ptr<float>(); auto tmp=act.data_ptr<float>();
  std::fill(dst,dst+h,0.f);
  int hits[64], count=0;
  for(int i=0;i<n;++i){int id=int(p[h+i])-start;if(id>=0 && id<w13.size(0))hits[count++]=id;}
  if(!count)return;
  std::sort(hits,hits+count);count=std::unique(hits,hits+count)-hits;
  auto x=packed.narrow(1,0,h);
  for(int k=0;k<count;++k){
    int id=hits[k];
    auto gu=at::_weight_int8pack_mm(x,w13[id],s13[id]);
    auto a=gu.data_ptr<float>();
    for(int j=0;j<d;++j){float g=std::min(a[j],float(limit)),u=std::clamp(a[j+d],float(-limit),float(limit));tmp[j]=(g/(1.f+std::exp(-g)))*u;}
    auto y=at::_weight_int8pack_mm(act,w2[id],s2[id]);auto v=y.data_ptr<float>();
    for(int i=0;i<n;++i)if(int(p[h+i])==start+id){float m=p[h+n+i];for(int j=0;j<h;++j)dst[j]+=v[j]*m;}
  }
}
TORCH_LIBRARY(r10,m){m.def("decode(Tensor packed, Tensor w13, Tensor s13, Tensor w2, Tensor s2, Tensor(a!) output, Tensor(b!) act, int start, float limit) -> ()");}
TORCH_LIBRARY_IMPL(r10,CPU,m){m.impl("decode",&decode);}

