#include <arm_neon.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

// Accumulate real FP32 activations against signed INT8 coefficients without
// introducing activation quantization. Rows are contiguous and 16-aligned in size.
static inline float dot(const float* x,const int8_t* w,int size){
    float32x4_t a=vdupq_n_f32(0),b=a,c=a,d=a;
    for(int j=0;j<size;j+=16){
        int8x16_t v=vld1q_s8(w+j);
        auto l=vmovl_s8(vget_low_s8(v)), h=vmovl_high_s8(v);
        a=vfmaq_f32(a,vld1q_f32(x+j),vcvtq_f32_s32(vmovl_s16(vget_low_s16(l))));
        b=vfmaq_f32(b,vld1q_f32(x+j+4),vcvtq_f32_s32(vmovl_high_s16(l)));
        c=vfmaq_f32(c,vld1q_f32(x+j+8),vcvtq_f32_s32(vmovl_s16(vget_low_s16(h))));
        d=vfmaq_f32(d,vld1q_f32(x+j+12),vcvtq_f32_s32(vmovl_high_s16(h)));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(a,b),vaddq_f32(c,d)));
}
extern "C" void moe(int n,int h,int m,float lim,const float*x,const int32_t*ids,const float*mix,
 const int8_t*A,const int8_t*B,const float*sa,const float*sb,const float*oa,const float*ob,
 float*act,float*y){
    float xs=0;
    if(oa) for(int i=0;i<h;++i) xs+=x[i];
    std::vector<float> sums(n,0);
    #pragma omp parallel
    {
      #pragma omp for schedule(static)
      for(int row=0;row<n*m;++row){
        int slot=row/m, j=row%m;
        size_t idx=size_t(ids[slot])*2*m+j;
        float g=dot(x,A+idx*h,h)*sa[idx]+(oa?xs*oa[idx]:0);
        float u=dot(x,A+(idx+m)*h,h)*sa[idx+m]+(oa?xs*oa[idx+m]:0);
        if(lim>0){g=std::min(lim,g);u=std::clamp(u,-lim,lim);}
        act[row]=(g/(1.f+std::exp(-g)))*u;
      }
      #pragma omp single
      if(ob) for(int k=0;k<n;++k) for(int j=0;j<m;++j) sums[k]+=act[k*m+j];
      #pragma omp for schedule(static)
      for(int j=0;j<h;++j){
        float result=0;
        for(int k=0;k<n;++k){
           size_t idx=size_t(ids[k])*h+j;
           result+=(dot(act+k*m,B+idx*m,m)*sb[idx]+(ob?sums[k]*ob[idx]:0))*mix[k];
        }
        y[j]=result;
      }
    }
}
