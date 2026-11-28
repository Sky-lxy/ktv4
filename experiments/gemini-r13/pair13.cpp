#include <ATen/ATen.h>
#include <ATen/ops/_weight_int8pack_mm.h>
#include <torch/library.h>
#include <algorithm>
#include <cmath>
#include <map>

at::Tensor pair_bridge(const at::Tensor& device_input, const at::Tensor& w13,
    const at::Tensor& s13,const at::Tensor& w2,const at::Tensor& s2,
    at::Tensor input,at::Tensor output,at::Tensor act,at::Tensor half,
    at::Tensor device_output,const at::Tensor& zero,int64_t start,double limit) {
    const auto h=output.size(1), d=act.size(1), n=(input.size(1)-h)/2;
    TORCH_CHECK(input.size(0)==2 && n==6 && input.is_contiguous() && output.is_contiguous());
    input.copy_(device_input,false);
    const float* src=input.data_ptr<float>();
    auto stride=input.size(1);
    std::map<int,int> owners;
    for(int row=0;row<2;++row)
        for(int slot=0;slot<n;++slot){
            int id=int(src[row*stride+h+slot])-start;
            if(id>=0 && id<w13.size(0)) owners[id]|=1<<row;
        }
    if(owners.empty())return zero;
    output.zero_();
    for(auto [id,mask]:owners){
        auto first=mask==2?1:0, rows=mask==3?2:1;
        auto packed=input.narrow(0,first,rows).narrow(1,0,h).contiguous();
        auto gu=at::_weight_int8pack_mm(packed,w13[id],s13[id]);
        auto tmp=act.narrow(0,0,rows);
        for(int r=0;r<rows;++r)
            for(int j=0;j<d;++j){
                auto base=gu.data_ptr<float>()+r*2*d;
                float g=std::min(base[j],float(limit)), u=std::clamp(base[d+j],-float(limit),float(limit));
                tmp.data_ptr<float>()[r*d+j]=(g/(1.f+std::exp(-g)))*u;
            }
        auto y=at::_weight_int8pack_mm(tmp,w2[id],s2[id]);
        for(int r=0;r<rows;++r){
            auto p=src+(r+first)*stride;
            for(int slot=0;slot<n;++slot)if(int(p[h+slot])-start==id){
                float mix=p[h+n+slot];
                for(int j=0;j<h;++j)output.data_ptr<float>()[(r+first)*h+j]+=y.data_ptr<float>()[r*h+j]*mix;
            }
        }
    }
    half.copy_(output); device_output.copy_(half,true);
    return device_output;
}
TORCH_LIBRARY(r13,m){
    m.def("pair(Tensor x,Tensor w13,Tensor s13,Tensor w2,Tensor s2,Tensor(a!) input,Tensor(b!) output,Tensor(c!) act,Tensor(d!) half,Tensor(e!) device_output,Tensor(f) zero,int start,float limit)->Tensor(e|f)", &pair_bridge);
}

