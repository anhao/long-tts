#pragma once
// Included in namespace v06 after Mat. The FP16 panels are expanded once
// when reading the model. No conversion or alignment assumptions in GEMM.
using float32x4_t = v128_t;
struct float32x4x2_t { v128_t val[2]; };
static inline v128_t vdupq_n_f32(float x) { return wasm_f32x4_splat(x); }
static inline v128_t vdupq_n_s32(int x) { return wasm_i32x4_splat(x); }
static inline v128_t vld1q_f32(const float* p) { return wasm_v128_load(p); }
static inline void vst1q_f32(float* p, v128_t x) { wasm_v128_store(p,x); }
static inline float32x4x2_t vld2q_f32(const float* p) {
    auto a=vld1q_f32(p), b=vld1q_f32(p+4);
    return {{wasm_i32x4_shuffle(a,b,0,2,4,6),wasm_i32x4_shuffle(a,b,1,3,5,7)}};
}
static inline void vst2q_f32(float* p, float32x4x2_t x) {
    auto a=x.val[0], b=x.val[1];
    vst1q_f32(p,wasm_i32x4_shuffle(a,b,0,4,1,5));
    vst1q_f32(p+4,wasm_i32x4_shuffle(a,b,2,6,3,7));
}
static inline v128_t vaddq_f32(v128_t a,v128_t b) { return wasm_f32x4_add(a,b); }
static inline v128_t vsubq_f32(v128_t a,v128_t b) { return wasm_f32x4_sub(a,b); }
static inline v128_t vnegq_f32(v128_t a) { return wasm_f32x4_neg(a); }
static inline v128_t vmulq_f32(v128_t a,v128_t b) { return wasm_f32x4_mul(a,b); }
static inline v128_t vmulq_n_f32(v128_t a,float b) { return vmulq_f32(a,vdupq_n_f32(b)); }
static inline v128_t vfmaq_f32(v128_t acc,v128_t a,v128_t b) {
#if defined(__wasm_relaxed_simd__)
    return wasm_f32x4_relaxed_madd(a,b,acc);
#else
    return vaddq_f32(acc,vmulq_f32(a,b));
#endif
}
static inline v128_t vfmsq_f32(v128_t acc,v128_t a,v128_t b) { return vsubq_f32(acc,vmulq_f32(a,b)); }
static inline v128_t vfmaq_n_f32(v128_t acc,v128_t a,float b) { return vfmaq_f32(acc,a,vdupq_n_f32(b)); }
static inline v128_t vfmsq_n_f32(v128_t acc,v128_t a,float b) { return vfmsq_f32(acc,a,vdupq_n_f32(b)); }
static inline v128_t vminq_f32(v128_t a,v128_t b) { return wasm_f32x4_pmin(a,b); }
static inline v128_t vmaxq_f32(v128_t a,v128_t b) { return wasm_f32x4_pmax(a,b); }
static inline v128_t vrndnq_f32(v128_t a) { return wasm_f32x4_nearest(a); }
static inline v128_t vcvtq_s32_f32(v128_t a) { return wasm_i32x4_trunc_sat_f32x4(a); }
static inline v128_t vreinterpretq_f32_s32(v128_t a) { return a; }
static inline v128_t vaddq_s32(v128_t a,v128_t b) { return wasm_i32x4_add(a,b); }
static inline v128_t vshlq_n_s32(v128_t a,int n) { return wasm_i32x4_shl(a,n); }
static inline v128_t vrecpeq_f32(v128_t a) { return wasm_f32x4_div(vdupq_n_f32(1.f),a); }
static inline v128_t vrecpsq_f32(v128_t a,v128_t b) { return vfmsq_f32(vdupq_n_f32(2.f),a,b); }
static inline float vaddvq_f32(v128_t x) {
    auto p=vaddq_f32(x,wasm_i32x4_shuffle(x,x,1,0,3,2));
    return wasm_f32x4_extract_lane(vaddq_f32(p,wasm_i32x4_shuffle(p,p,2,3,0,1)),0);
}

struct Linear {
    int a,b;
    vector<float> w,bias;
    // Four frames share a weight panel. Keep all sixteen accumulators in
    // vector locals across the K loop and handle narrow heads at store time.
    template<int Rows>
    static inline void panel(const float* x, float* y, const float* wt,
                             const float* bs,int k,int stride,int cols) {
        v128_t sums[Rows][4];
        #pragma clang loop unroll(full)
        for (int r=0;r<Rows;r++) {
            #pragma clang loop unroll(full)
            for (int c=0;c<4;c++) sums[r][c]=vld1q_f32(bs+4*c);
        }
        #pragma clang loop unroll(disable)
        for (int t=0;t<k;t++,wt+=16) {
            auto w0=vld1q_f32(wt), w1=vld1q_f32(wt+4);
            auto w2=vld1q_f32(wt+8), w3=vld1q_f32(wt+12);
            #pragma clang loop unroll(full)
            for (int r=0;r<Rows;r++) {
                auto h=vdupq_n_f32(x[r*k+t]);
                sums[r][0]=vfmaq_f32(sums[r][0],w0,h);
                sums[r][1]=vfmaq_f32(sums[r][1],w1,h);
                sums[r][2]=vfmaq_f32(sums[r][2],w2,h);
                sums[r][3]=vfmaq_f32(sums[r][3],w3,h);
            }
        }
        #pragma clang loop unroll(full)
        for (int r=0;r<Rows;r++) {
            float tmp[16];
            auto dst=cols==16 ? y+r*stride : tmp;
            #pragma clang loop unroll(full)
            for (int c=0;c<4;c++) vst1q_f32(dst+4*c,sums[r][c]);
            if(cols<16) memcpy(y+r*stride,tmp,cols*sizeof(float));
        }
    }
    Mat operator()(const Mat& x) const {
        check(x.c==a,"linear shape");
        Mat y(x.n,b);
        for(int j=0;j<b;j+=16) {
            const float* wj=w.data()+j*a;
            const float* bj=bias.data()+j;
            int cols=min(16,b-j), i=0;
            for(;i+4<=x.n;i+=4) panel<4>(x[i],y[i]+j,wj,bj,a,b,cols);
            for(;i<x.n;i++) panel<1>(x[i],y[i]+j,wj,bj,a,b,cols);
        }
        return y;
    }
};
