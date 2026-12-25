/* FC-NCA (8-fire) one step, 4 cells at a time. Same equations as src/models/fc_nca_v2.py. */
#include <wasm_simd128.h>
#define MAXN (128*72)
#define P 56
typedef v128_t V;
static float W1[128*P],B1[128],W2[64*128],B2[64],W3[8*64],B3[8],K[8*9];
static float st[4][MAXN],fire[MAXN],fuel[MAXN],hid[6][MAXN],f2[MAXN],u2[MAXN],h2[6][MAXN],rate[MAXN];
static float X[P][MAXN+4];
#define E(n) __attribute__((export_name(#n))) float* n(void)
E(pW1){return W1;} E(pB1){return B1;} E(pW2){return W2;} E(pB2){return B2;} E(pW3){return W3;} E(pB3){return B3;} E(pK){return K;}
E(pStatic){return st[0];} E(pFire){return fire;} E(pFuel){return fuel;} E(pHidden){return hid[0];} E(pRate){return rate;}
#define S wasm_f32x4_splat
#define add wasm_f32x4_add
#define sub wasm_f32x4_sub
#define mul wasm_f32x4_mul
static inline V vexp(V x){
  x=wasm_f32x4_pmin(wasm_f32x4_pmax(x,S(-87.f)),S(87.f));
  V n=wasm_f32x4_nearest(mul(x,S(1.44269504088896341f)));
  V r=sub(sub(x,mul(n,S(0.693359375f))),mul(n,S(-2.12194440e-4f)));
  V y=S(1.9875691500e-4f);
  y=add(mul(y,r),S(1.3981999507e-3f)); y=add(mul(y,r),S(8.3334519073e-3f)); y=add(mul(y,r),S(4.1665795894e-2f));
  y=add(mul(y,r),S(1.6666665459e-1f)); y=add(mul(y,r),S(5.0000001201e-1f)); y=add(mul(y,r),S(1.f)); y=add(mul(y,r),S(1.f));
  V e=wasm_i32x4_shl(wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(n),wasm_i32x4_splat(127)),23);
  return mul(y,e);
}
static inline V sig(V x){return wasm_f32x4_div(S(1.f),add(S(1.f),vexp(sub(S(0.f),x))));}
static void bank(const float*a,int H,int W,int zero,float**o){
  for(int y=0;y<H;y++)for(int x=0;x<W;x++){
    float n[9];int k=0;
    for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++,k++){
      int yy=y+dy,xx=x+dx,out=yy<0||yy>=H||xx<0||xx>=W;
      if(out&&zero){n[k]=0;continue;}
      yy=yy<0?0:yy>=H?H-1:yy;xx=xx<0?0:xx>=W?W-1:xx;n[k]=a[yy*W+xx];}
    int i=y*W+x;
    o[0][i]=n[4];
    o[1][i]=(n[2]-n[0]+2*(n[5]-n[3])+n[8]-n[6])/8;
    o[2][i]=(n[6]-n[0]+2*(n[7]-n[1])+n[8]-n[2])/8;
    o[3][i]=(n[0]+n[1]+n[2]+n[3]+n[5]+n[6]+n[7]+n[8]-8*n[4])/8;
  }}
static inline void layer(const float*W,const float*B,int in,int out,const V*x,V*y){
  for(int j=0;j<out;j+=4){
    const float*w0=W+j*in,*w1=w0+in,*w2=w1+in,*w3=w2+in;
    V a=S(B[j]),b=S(B[j+1]),c=S(B[j+2]),d=S(B[j+3]);
    for(int i=0;i<in;i++){V v=x[i];
      a=add(a,mul(S(w0[i]),v));b=add(b,mul(S(w1[i]),v));c=add(c,mul(S(w2[i]),v));d=add(d,mul(S(w3[i]),v));}
    y[j]=a;y[j+1]=b;y[j+2]=c;y[j+3]=d;}
}
static int ready;
__attribute__((export_name("reset"))) void reset(void){ready=0;}
__attribute__((export_name("step"))) void step(int H,int W){
  int N=H*W;float*o[4];
  #define BANK(a,c,z) {for(int q=0;q<4;q++)o[q]=X[(c)*4+q];bank(a,H,W,z,o);}
  if(!ready){for(int c=0;c<4;c++)BANK(st[c],c,0);ready=1;}
  BANK(fire,4,1);BANK(fuel,5,0);for(int c=0;c<6;c++)BANK(hid[c],6+c,1);
  for(int y=0;y<H;y++)for(int x=0;x<W;x++){
    float n[9],mx=0;int k=0,i=y*W+x;
    for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++,k++){int yy=y+dy,xx=x+dx;
      n[k]=(yy<0||yy>=H||xx<0||xx>=W)?0:fire[yy*W+xx];if(n[k]>mx)mx=n[k];}
    for(int q=0;q<8;q++){float s=0;for(k=0;k<9;k++)s+=K[q*9+k]*n[k];X[48+q][i]=s;}
    rate[i]=mx>0.01f?1.f:0.f;}
  V x[P],a[128],b[64],y[8];V one=S(1.f),zero=S(0.f);
  for(int i=0;i<N;i+=4){
    for(int p=0;p<P;p++)x[p]=wasm_v128_load(&X[p][i]);
    layer(W1,B1,P,128,x,a);for(int j=0;j<128;j++)a[j]=mul(a[j],sig(a[j]));
    layer(W2,B2,128,64,a,b);for(int j=0;j<64;j++)b[j]=mul(b[j],sig(b[j]));
    layer(W3,B3,64,8,b,y);
    V u=wasm_f32x4_pmax(wasm_v128_load(&fuel[i]),zero),f=wasm_v128_load(&fire[i]);
    V du=mul(mul(wasm_v128_load(&rate[i]),sig(y[0])),u);
    wasm_v128_store(&u2[i],wasm_f32x4_pmax(sub(u,du),zero));
    wasm_v128_store(&f2[i],wasm_f32x4_pmin(wasm_f32x4_pmax(add(mul(sub(one,sig(y[1])),f),du),zero),one));
    for(int c=0;c<6;c++){V e=vexp(mul(S(2.f),wasm_f32x4_pmin(wasm_f32x4_pmax(y[2+c],S(-20.f)),S(20.f))));
      V t=wasm_f32x4_div(sub(e,one),add(e,one));
      wasm_v128_store(&h2[c][i],add(mul(S(0.7f),wasm_v128_load(&hid[c][i])),mul(S(0.3f),t)));}
  }
  __builtin_memcpy(fire,f2,N*4);__builtin_memcpy(fuel,u2,N*4);__builtin_memcpy(hid,h2,sizeof hid);
}
