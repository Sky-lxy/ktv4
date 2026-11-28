#include <cmath>
#include <algorithm>
extern "C" void sink4(const float* x,const float* scale,const float* bias,float *out,float eps,int iters){
  for(int i=0;i<8;i++){
    float z=x[i]*scale[i/4]+bias[i], v=std::exp(-std::fabs(z));
    float sigmoid=z>=0 ? 1.f/(1.f+v) : v/(1.f+v);
    out[i]=i<4 ? sigmoid+eps : 2.f*sigmoid;
  }
  float* m=out+8;
  for(int i=0;i<16;i++) m[i]=x[i+8]*scale[2]+bias[i+8];
  for(int i=0;i<4;i++){
    float *r=m+i*4, mx=*std::max_element(r,r+4);
    for(int j=0;j<4;j++) r[j]=std::exp(r[j]-mx);
  }
  for(int k=0;k<iters;k++){
    for(int i=0;i<4;i++){
      float *r=m+4*i,s=r[0]+r[1]+r[2]+r[3]+(k?eps:0.f);
      for(int j=0;j<4;j++) r[j]=r[j]/s+(k?0.f:eps);
    }
    for(int j=0;j<4;j++){
      float s=m[j]+m[4+j]+m[8+j]+m[12+j]+eps;
      for(int i=0;i<4;i++) m[4*i+j]/=s;
    }
  }
}

