#!/usr/bin/env python3
"""Apply Wave 8 Thor sm_110a optimizations cleanly & idempotently to /home/nvidia/gr8_thor:
  1. engine/attn/thor_tc05_qo.cuh + prefill-qo-bind.cuh:
     THOR_TC05_QO=3 Warp-Specialized Producer/Consumer MXFP8 tcgen05 QO Attention
     (Warps 4..7 async cp.async K producer + Warps 0..3 515-TFLOPS MXFP8 QK+Softmax+PV consumer,
      fused INT4->MXFP8 prepass_mxf8 in existing p->table with 0 extra VRAM, L2::evict_first on q/out).
  2. engine/attn/thor_tc05_idx.cuh + prefill-index-team-rows.cuh:
     THOR_TC05_IDX=2 Native FP8 E4M3 tcgen05 kind::f8f6f4 N=256 Pipelined Indexer Score
     (515 TFLOPS, 0 FP16 key expansion, q8/wq in upper half of p->ikey with 0 extra VRAM, st.cs on scores).
  3. engine/kernels/thor_tc05_wt.cuh:
     FC2T_G_PER_CTA = 8 (proven -175 to -193 ms across 75 MoE layers).
"""
from pathlib import Path

ROOT = Path("/home/nvidia/gr8_thor")

QO_W8_APPEND = r'''
// ============================================================================
// Wave 8 (THOR_TC05_QO=3): Warp-Specialized Producer/Consumer MXFP8 tcgen05 QO
//   - Fused INT4 KV -> MXFP8 (k8[640B] + ks[4B]) inside existing p->table (0 extra VRAM)
//   - Warps 4..7 (128 thr): async cp.async K producer for chunk+1
//   - Warps 0..3 (128 thr): 515 TFLOPS MXFP8 tcgen05 QK + 4-thr/head 1-pass softmax + PV
//   - L2::evict_first on q loads and out stores -> eliminates 32K L2 eviction cliff!
// ============================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1100
__device__ __forceinline__ uint4 qo_ld128_ef(const void* p) {
    uint4 r;
    asm volatile("{\n .reg .b64 pol;\n createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], pol;\n}"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ void qo_st128_ef(void* p, uint4 v) {
    asm volatile("{\n .reg .b64 pol;\n createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n st.global.L1::no_allocate.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, pol;\n}"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ constexpr uint32_t idesc_mxf8(int M, int N, int a_sf, int b_sf, int at = 0, int bt = 0) {
    return ((b_sf & 3u) << 4) | (uint32_t(at & 1) << 15) | (uint32_t(bt & 1) << 16)
         | (((N >> 3) & 0x3Fu) << 17) | (1u << 23) | (((M >> 4) & 0x1Fu) << 24) | ((a_sf & 3u) << 29);
}
__device__ __forceinline__ void tmem_st_x4(uint32_t rg, uint32_t tcol, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1,%2,%3,%4};"
                 :: "r"(((32u * rg) << 16) | tcol), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void mma_mxf8(uint32_t tc, uint64_t da, uint64_t db, uint32_t idesc, uint32_t tsfa, uint32_t tsfb, uint32_t acc) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %6, 0;\n"
                 "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X [%0], %1, %2, %3, [%4], [%5], p;\n}"
                 :: "r"(tc), "l"(da), "l"(db), "r"(idesc), "r"(tsfa), "r"(tsfb), "r"(acc) : "memory");
}
__device__ __forceinline__ void bar_cons_128() { asm volatile("bar.sync 1, 128;" ::: "memory"); }
#endif

__device__ __forceinline__ float qo_fast_ex2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ uint16_t qo_f2_e4m3x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(a), "f"(b));
    return r;
#else
    (void)a; (void)b; return 0u;
#endif
}
__device__ __forceinline__ uint8_t qo_amax_to_ue8m0(float amax, float& inv) {
    if (amax <= 0.f || !isfinite(amax)) { inv = 1.f; return 127u; }
    int e = int((__float_as_uint(amax) >> 23) & 0xFFu) - 7;
    if (e < 1) e = 1;
    if (e > 254) e = 254;
    inv = __uint_as_float(uint32_t(254 - e) << 23);
    return uint8_t(e);
}
__device__ __forceinline__ float qo_ue8m0_to_f(uint8_t e) {
    return __uint_as_float(uint32_t(e) << 23);
}

#if G6_KV4
template <bool FOLD = false>
__global__ void __launch_bounds__(256) prepass_mxf8_kv4(
    const uint8_t* __restrict__ records,
    uint8_t* __restrict__ k8, uint8_t* __restrict__ ks, uint8_t* __restrict__ bad,
    int tokens, int start_key = 0)
{
    __shared__ uint8_t sm_q[8][256];
    __shared__ half sm_sc[8][16];
    __shared__ float sm_v[8][512];

    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int key = start_key + blockIdx.x * 8 + w;
    if (key >= tokens) return;
    const uint8_t* p = records + (int64_t)key * g6kv::ROW;

    reinterpret_cast<uint2*>(sm_q[w])[lane] = reinterpret_cast<const uint2*>(p)[lane];
    if (lane < 16) sm_sc[w][lane] = reinterpret_cast<const half*>(p + g6kv::SCALE_OFF)[lane];
    __syncwarp();

    float x[16];
    const int byte_off = lane >> 1;
    const int nib_sh = (lane & 1) * 4;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        const uint8_t b = sm_q[w][byte_off + 16 * k];
        x[k] = (float)(((b >> nib_sh) & 15) - 8) * __half2float(sm_sc[w][k]);
    }
    if constexpr (!FOLD) ga::fwht16(x, lane);

    bool nf = false;
    float am = 0.f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        const float v = FOLD ? x[k] : (x[k] * ga::HSCALE);
        nf |= !isfinite(v);
        am = fmaxf(am, fabsf(v));
        sm_v[w][lane + 32 * k] = v;
    }
    for (int d = 16; d; d >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, d));
    float inv_v;
    const uint8_t ev = qo_amax_to_ue8m0(am, inv_v);
    __syncwarp();

    const float* vr = sm_v[w] + lane * 16;
    uint32_t w0 = uint32_t(qo_f2_e4m3x2(vr[0]*inv_v,  vr[1]*inv_v))  | (uint32_t(qo_f2_e4m3x2(vr[2]*inv_v,  vr[3]*inv_v))  << 16);
    uint32_t w1 = uint32_t(qo_f2_e4m3x2(vr[4]*inv_v,  vr[5]*inv_v))  | (uint32_t(qo_f2_e4m3x2(vr[6]*inv_v,  vr[7]*inv_v))  << 16);
    uint32_t w2 = uint32_t(qo_f2_e4m3x2(vr[8]*inv_v,  vr[9]*inv_v))  | (uint32_t(qo_f2_e4m3x2(vr[10]*inv_v, vr[11]*inv_v)) << 16);
    uint32_t w3 = uint32_t(qo_f2_e4m3x2(vr[12]*inv_v, vr[13]*inv_v)) | (uint32_t(qo_f2_e4m3x2(vr[14]*inv_v, vr[15]*inv_v)) << 16);
    uint8_t* dst = k8 + (int64_t)key * 640;
    reinterpret_cast<uint4*>(dst)[lane] = make_uint4(w0, w1, w2, w3);

    const __nv_bfloat162 b2 = reinterpret_cast<const __nv_bfloat162*>(p + g6kv::ROPE_OFF)[lane];
    const float r0 = __bfloat162float(b2.x), r1 = __bfloat162float(b2.y);
    nf |= !isfinite(r0) | !isfinite(r1);
    float amr = fmaxf(fabsf(r0), fabsf(r1));
    for (int d = 16; d; d >>= 1) amr = fmaxf(amr, __shfl_xor_sync(0xffffffffu, amr, d));
    float inv_r;
    const uint8_t er = qo_amax_to_ue8m0(amr, inv_r);
    reinterpret_cast<uint16_t*>(dst + 512)[lane] = qo_f2_e4m3x2(r0 * inv_r, r1 * inv_r);
    reinterpret_cast<uint16_t*>(dst + 576)[lane] = 0u;

    nf = __any_sync(0xffffffffu, nf);
    if (lane == 0) {
        bad[key] = (uint8_t)nf;
        uint8_t* kp = ks + (int64_t)key * 4;
        kp[0] = ev; kp[1] = er; kp[2] = 0; kp[3] = 0;
    }
}
#endif

struct Mxf8Args {
    const half* q;
    const uint8_t* k8;
    const uint8_t* ks;
    const uint8_t* bad;
    const int* ids;
    const int* positions;
    half* context;
    unsigned* error;
    int rows, heads, tokens;
};

constexpr size_t QO_MX8_WS_SMEM = 2 * 5 * 16384 + 5 * 4096 + 4096 + 16384 + 4096; // 208,896 B <= 227 KB!

__global__ void __launch_bounds__(256, 1) core_tc05_mxf8_ws(Mxf8Args a)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1100
    constexpr float SCALE_LOG2E = 0.0625f * 1.44269504088896340736f;
    extern __shared__ __align__(1024) uint8_t sm[];
    uint8_t* const sK0 = sm;
    uint8_t* const sK1 = sK0 + 5 * 16384;
    uint8_t* const sQ  = sK1 + 5 * 16384;
    uint8_t* const sP  = sQ  + 5 * 4096;
    float* const sScore = reinterpret_cast<float*>(sP + 4096);
    half* const sOut   = reinterpret_cast<half*>(sK0);
    int* const sKid0   = reinterpret_cast<int*>(sScore + 4096);
    int* const sKid1   = sKid0 + 128;
    uint8_t* const sKev0 = reinterpret_cast<uint8_t*>(sKid1 + 128);
    uint8_t* const sKev1 = sKev0 + 128;
    uint8_t* const sKrp0 = sKev1 + 128;
    uint8_t* const sKrp1 = sKrp0 + 128;
    uint32_t* const sSp = reinterpret_cast<uint32_t*>(sKrp1 + 128);
    float* const sAlpha = reinterpret_cast<float*>(sSp + 32);
    float* const sDenom = sAlpha + 32;
    uint32_t* const sQsf = reinterpret_cast<uint32_t*>(sDenom + 32);
    int* const sNeedScale = reinterpret_cast<int*>(sQsf + 64);
    int* const sLast = sNeedScale + 4; // 8 ints
    int* const sEnd  = sLast + 8;      // 1 int
    uint64_t* const mbar = reinterpret_cast<uint64_t*>(sEnd + 4);
    uint32_t* const tbase_p = reinterpret_cast<uint32_t*>(mbar + 2);

    const int row = blockIdx.x, h0 = blockIdx.y * 32;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int position = a.positions[row];
    unsigned err = 0u;

    if (tid < 2) mbar_init(smem_u32(mbar + tid), 1);
    if (warp == 0) tmem_alloc(smem_u32(tbase_p), 256);

    const int* rid = a.ids + (int64_t)row * QO_TOP;
    int end_loc = 0;
    for (int j = tid; j < QO_TOP; j += 256) {
        const int id = __ldg(rid + j);
        if (id >= 0 && id < a.tokens && id <= position) end_loc = max(end_loc, j + 1);
    }
    for (int d = 16; d; d >>= 1) end_loc = max(end_loc, __shfl_down_sync(0xffffffffu, end_loc, d));
    if (lane == 0) sLast[warp] = end_loc;
    __syncthreads();
    if (tid == 0) {
        int mx = 0;
        for (int j = 0; j < 8; ++j) mx = max(mx, sLast[j]);
        *sEnd = mx;
        if (!mx) err |= 16u;
    }
    __syncthreads();
    const int valid_end = *sEnd;
    const int chunks = (valid_end + 127) >> 7;
    const uint32_t tbase = *tbase_p;

    if (chunks == 0) {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        for (int p = 0; p < 4; ++p) {
            for (int u = 0; u < 2; ++u) {
                const int idx = tid + u * 256, h = idx >> 4, ch2 = idx & 15;
                if (h0 + h < a.heads)
                    qo_st128_ef(a.context + ((int64_t)row * a.heads + h0 + h) * QO_VALUE + p * 128 + ch2 * 8, z4);
            }
        }
        for (int d = 16; d; d >>= 1) err |= __shfl_xor_sync(0xffffffffu, err, d);
        if (lane == 0) sLast[warp] = (int)err;
        __syncthreads();
        if (tid == 0) {
            unsigned e = 0u;
            for (int j = 0; j < 8; ++j) e |= (unsigned)sLast[j];
            if (e) atomicOr(a.error, e);
        }
        if (warp == 0) tmem_dealloc(tbase, 256);
        return;
    }

    const uint32_t sk0_u = smem_u32(sK0), sk1_u = smem_u32(sK1), sq_u = smem_u32(sQ), sp_u = smem_u32(sP);

    auto prod_load_k = [&](int chunk, int stg) {
        const int base = chunk * 128;
        const int pw = warp - 4;
        const int ch = lane & 7, sub = lane >> 3;
        const uint32_t dst_sk = stg ? sk1_u : sk0_u;
        int* sKid = stg ? sKid1 : sKid0;
        uint8_t* sKev = stg ? sKev1 : sKev0;
        uint8_t* sKrp = stg ? sKrp1 : sKrp0;
        int k_arr[8], id_arr[8];
        bool ok_arr[8];
        #pragma unroll
        for (int pass = 0; pass < 8; ++pass) {
            const int k = pw * 32 + pass * 4 + sub;
            const int jj = base + k;
            const int id = (jj < valid_end) ? __ldg(rid + jj) : -1;
            const bool ok = (id >= 0 && id < a.tokens && id <= position);
            k_arr[pass] = k; id_arr[pass] = id; ok_arr[pass] = ok;
        }
        #pragma unroll
        for (int pass = 0; pass < 8; ++pass) {
            const int k = k_arr[pass], id = id_arr[pass];
            const bool ok = ok_arr[pass];
            const uint8_t* src = a.k8 + (int64_t)(ok ? id : 0) * 640 + ch * 16;
            const uint32_t off = k * 128 + ((ch ^ (k & 7)) << 4);
            #pragma unroll
            for (int s = 0; s < 5; ++s) cp16_cg(dst_sk + s * 16384u + off, src + s * 128, ok);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        if (ch == 0) {
            #pragma unroll
            for (int pass = 0; pass < 8; ++pass) {
                const int k = k_arr[pass], id = id_arr[pass];
                const bool ok = ok_arr[pass];
                sKid[k] = ok ? id : -1;
                if (ok && a.bad[id]) err |= 4u;
                const uint32_t ksc = ok ? __ldg(reinterpret_cast<const uint32_t*>(a.ks + (int64_t)id * 4)) : 0x00007f7fu;
                sKev[k] = uint8_t(ksc & 0xFFu);
                sKrp[k] = uint8_t((ksc >> 8) & 0xFFu);
            }
        }
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    };

    if (warp >= 4) {
        prod_load_k(0, 0);
    } else {
        #pragma unroll
        for (int hi = 0; hi < 8; ++hi) {
            const int h = warp * 8 + hi;
            const bool valid_h = (h0 + h < a.heads);
            const half* qrow = a.q + ((int64_t)row * a.heads + (valid_h ? (h0 + h) : 0)) * QO_WIDTH;
            const uint4 h0v = valid_h ? qo_ld128_ef(qrow + lane * 16) : make_uint4(0u,0u,0u,0u);
            const uint4 h1v = valid_h ? qo_ld128_ef(qrow + lane * 16 + 8) : make_uint4(0u,0u,0u,0u);
            auto h2_max = [&](uint32_t u) {
                const half2 pv = *reinterpret_cast<const half2*>(&u);
                const float f0 = __low2float(pv), f1 = __high2float(pv);
                if (valid_h && (!isfinite(f0) || !isfinite(f1))) err |= 4u;
                return fmaxf(fabsf(f0), fabsf(f1));
            };
            float am = fmaxf(fmaxf(h2_max(h0v.x), h2_max(h0v.y)), fmaxf(h2_max(h0v.z), h2_max(h0v.w)));
            am = fmaxf(am, fmaxf(fmaxf(h2_max(h1v.x), h2_max(h1v.y)), fmaxf(h2_max(h1v.z), h2_max(h1v.w))));
            for (int d = 16; d; d >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, d));
            float inv_q; uint8_t eq = qo_amax_to_ue8m0(am, inv_q);
            auto q2 = [&](uint32_t u) { const half2 pv = *reinterpret_cast<const half2*>(&u); return qo_f2_e4m3x2(__low2float(pv)*inv_q, __high2float(pv)*inv_q); };
            uint32_t q0 = uint32_t(q2(h0v.x)) | (uint32_t(q2(h0v.y)) << 16), q1 = uint32_t(q2(h0v.z)) | (uint32_t(q2(h0v.w)) << 16);
            uint32_t q2v = uint32_t(q2(h1v.x)) | (uint32_t(q2(h1v.y)) << 16), q3 = uint32_t(q2(h1v.z)) | (uint32_t(q2(h1v.w)) << 16);
            *reinterpret_cast<uint4*>(sQ + (lane >> 3) * 4096 + h * 128 + (((lane & 7) ^ (h & 7)) << 4)) = make_uint4(q0, q1, q2v, q3);

            const half2 r2 = valid_h ? *reinterpret_cast<const half2*>(qrow + 512 + lane * 2) : __float2half2_rn(0.f);
            const float r0 = __low2float(r2), r1 = __high2float(r2);
            if (valid_h && (!isfinite(r0) || !isfinite(r1))) err |= 4u;
            float amr = fmaxf(fabsf(r0), fabsf(r1));
            for (int d = 16; d; d >>= 1) amr = fmaxf(amr, __shfl_xor_sync(0xffffffffu, amr, d));
            float inv_qr; uint8_t eqr = qo_amax_to_ue8m0(amr, inv_qr);
            const int rch = lane >> 3, rbo = (lane & 7) * 2;
            *reinterpret_cast<uint16_t*>(sQ + 4 * 4096 + h * 128 + ((rch ^ (h & 7)) << 4) + rbo) = qo_f2_e4m3x2(r0 * inv_qr, r1 * inv_qr);
            *reinterpret_cast<uint16_t*>(sQ + 4 * 4096 + h * 128 + (((rch + 4) ^ (h & 7)) << 4) + rbo) = 0u;
            if (lane == 0) { sQsf[h] = uint32_t(eq) * 0x01010101u; sQsf[32 + h] = uint32_t(eqr) * 0x01010101u; }
        }
    }
    __syncthreads();

    const uint32_t tc_s = tbase, tc_o = tbase + 32u;
    const uint32_t t_sfq_kv = tbase + 160u, t_sfq_rp = tbase + 164u, t_sfk_kv = tbase + 168u, t_sfk_rp = tbase + 172u;
    const uint32_t t_sfa_one = tbase + 176u, t_sfp = tbase + 180u, mbar_u = smem_u32(mbar);

    if (warp < 4) {
        const uint32_t qkv = sQsf[lane], qrp = sQsf[32 + lane];
        tmem_st_x4(warp, t_sfq_kv, qkv, qkv, qkv, qkv);
        tmem_st_x4(warp, t_sfq_rp, qrp, qrp, qrp, qrp);
        tmem_st_x4(warp, t_sfa_one, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu);
    }

    const int sh = tid >> 2, grp4 = tid & 3;
    float rmax = -INFINITY, rsum = 0.f;
    uint32_t pqk = 0u, ppv = 0u;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int stg = chunk & 1, nstg = stg ^ 1;
        if (warp >= 4) {
            if (chunk + 1 < chunks) prod_load_k(chunk + 1, nstg);
        } else {
            const uint32_t cur_sk = stg ? sk1_u : sk0_u;
            const int* sKid = stg ? sKid1 : sKid0;
            const uint8_t* sKev = stg ? sKev1 : sKev0;
            const uint8_t* sKrp = stg ? sKrp1 : sKrp0;

            tmem_st_x4(warp, t_sfk_kv, uint32_t(sKev[lane])*0x01010101u, uint32_t(sKev[32+lane])*0x01010101u,
                                       uint32_t(sKev[64+lane])*0x01010101u, uint32_t(sKev[96+lane])*0x01010101u);
            tmem_st_x4(warp, t_sfk_rp, uint32_t(sKrp[lane])*0x01010101u, uint32_t(sKrp[32+lane])*0x01010101u,
                                       uint32_t(sKrp[64+lane])*0x01010101u, uint32_t(sKrp[96+lane])*0x01010101u);
            asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
            bar_cons_128();
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

            if (warp == 0 && elect_one()) {
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const uint32_t k0 = cur_sk + s * 16384u, q0 = sq_u + s * 4096u;
                    mma_mxf8(tc_s, desc_sw128_k(k0),    desc_sw128_k(q0),    idesc_mxf8(128, 32, 0, 0), t_sfk_kv, t_sfq_kv, s ? 1u : 0u);
                    mma_mxf8(tc_s, desc_sw128_k(k0+32), desc_sw128_k(q0+32), idesc_mxf8(128, 32, 1, 1), t_sfk_kv, t_sfq_kv, 1u);
                    mma_mxf8(tc_s, desc_sw128_k(k0+64), desc_sw128_k(q0+64), idesc_mxf8(128, 32, 2, 2), t_sfk_kv, t_sfq_kv, 1u);
                    mma_mxf8(tc_s, desc_sw128_k(k0+96), desc_sw128_k(q0+96), idesc_mxf8(128, 32, 3, 3), t_sfk_kv, t_sfq_kv, 1u);
                }
                const uint32_t kr = cur_sk + 4 * 16384u, qr = sq_u + 4 * 4096u;
                mma_mxf8(tc_s, desc_sw128_k(kr),    desc_sw128_k(qr),    idesc_mxf8(128, 32, 0, 0), t_sfk_rp, t_sfq_rp, 1u);
                mma_mxf8(tc_s, desc_sw128_k(kr+32), desc_sw128_k(qr+32), idesc_mxf8(128, 32, 1, 1), t_sfk_rp, t_sfq_rp, 1u);
                mma_commit(mbar_u);
            }
            if (tid == 0) mbar_wait(mbar_u, pqk);
            pqk ^= 1u;
            bar_cons_128();
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

            uint32_t s0[16], s1[16];
            tmem_ld_x16(warp, tc_s + 0u, s0); tmem_ld_x16(warp, tc_s + 16u, s1);
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            const int k = warp * 32 + lane; const bool ok = (sKid[k] >= 0);
            #pragma unroll
            for (int h = 0; h < 16; ++h) {
                const float v0 = __uint_as_float(s0[h]) * SCALE_LOG2E;
                const float v1 = __uint_as_float(s1[h]) * SCALE_LOG2E;
                if (ok && h0 + h < a.heads && !isfinite(v0)) err |= 4u;
                if (ok && h0 + h + 16 < a.heads && !isfinite(v1)) err |= 4u;
                sScore[h * 128 + (k ^ h)]             = ok ? v0 : -1e30f;
                sScore[(h + 16) * 128 + (k ^ (h+16))] = ok ? v1 : -1e30f;
            }
            if (tid == 0) *sNeedScale = 0;
            bar_cons_128();

            float x[32], lmax = -1e30f;
            const int kb = grp4 * 32;
            #pragma unroll
            for (int i = 0; i < 32; ++i) { x[i] = sScore[sh * 128 + ((kb + i) ^ sh)]; lmax = fmaxf(lmax, x[i]); }
            lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 2, 4));
            lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 1, 4));
            const float nmax = fmaxf(rmax, lmax);
            const float alpha = (chunk > 0 && isfinite(rmax)) ? qo_fast_ex2(rmax - nmax) : 0.f;
            float part = 0.f, p_am = 0.f;
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                const float ev = (x[i] > -1e29f) ? qo_fast_ex2(x[i] - nmax) : 0.f;
                part += ev;
                x[i] = ev * qo_ue8m0_to_f(sKev[kb + i]);
                p_am = fmaxf(p_am, x[i]);
            }
            part += __shfl_xor_sync(0xffffffffu, part, 2, 4);
            part += __shfl_xor_sync(0xffffffffu, part, 1, 4);
            rsum = rsum * alpha + part; rmax = nmax;
            if (grp4 == 0) { sAlpha[sh] = alpha; sDenom[sh] = rsum; if (chunk > 0 && alpha < 1.f) atomicOr(sNeedScale, 1); }
            float inv_p; const uint8_t ep = qo_amax_to_ue8m0(p_am, inv_p);
            uint32_t m0 = uint32_t(ep) << (grp4 * 8);
            m0 |= __shfl_xor_sync(0xffffffffu, m0, 2, 4); m0 |= __shfl_xor_sync(0xffffffffu, m0, 1, 4);
            if (grp4 == 0) sSp[sh] = m0;
            #pragma unroll
            for (int h2 = 0; h2 < 2; ++h2) {
                const int j = h2 * 16;
                uint32_t w0 = uint32_t(qo_f2_e4m3x2(x[j+0]*inv_p, x[j+1]*inv_p))   | (uint32_t(qo_f2_e4m3x2(x[j+2]*inv_p, x[j+3]*inv_p)) << 16);
                uint32_t w1 = uint32_t(qo_f2_e4m3x2(x[j+4]*inv_p, x[j+5]*inv_p))   | (uint32_t(qo_f2_e4m3x2(x[j+6]*inv_p, x[j+7]*inv_p)) << 16);
                uint32_t w2 = uint32_t(qo_f2_e4m3x2(x[j+8]*inv_p, x[j+9]*inv_p))   | (uint32_t(qo_f2_e4m3x2(x[j+10]*inv_p, x[j+11]*inv_p)) << 16);
                uint32_t w3 = uint32_t(qo_f2_e4m3x2(x[j+12]*inv_p, x[j+13]*inv_p)) | (uint32_t(qo_f2_e4m3x2(x[j+14]*inv_p, x[j+15]*inv_p)) << 16);
                *reinterpret_cast<uint4*>(sP + sh * 128 + (((grp4 * 2 + h2) ^ (sh & 7)) << 4)) = make_uint4(w0, w1, w2, w3);
            }
            bar_cons_128();

            const uint32_t spv = sSp[lane];
            tmem_st_x4(warp, t_sfp, spv, spv, spv, spv);
            if (*sNeedScale) {
                float al[32]; for (int h=0;h<32;++h) al[h] = sAlpha[h];
                for (int p = 0; p < 4; ++p) {
                    uint32_t o0[16], o1[16];
                    tmem_ld_x16(warp, tc_o + p * 32u + 0u, o0); tmem_ld_x16(warp, tc_o + p * 32u + 16u, o1);
                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                    for (int h = 0; h < 16; ++h) { o0[h] = __float_as_uint(__uint_as_float(o0[h])*al[h]); o1[h] = __float_as_uint(__uint_as_float(o1[h])*al[h+16]); }
                    tmem_st_x16(warp, tc_o + p * 32u + 0u, o0); tmem_st_x16(warp, tc_o + p * 32u + 16u, o1);
                }
            }
            asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
            bar_cons_128();
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

            if (warp == 0 && elect_one()) {
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const uint32_t tc_p = tc_o + p * 32u, v0 = cur_sk + p * 16384u;
                    mma_mxf8(tc_p, desc_sw128_k(v0 + 0),     desc_sw128_k(sp_u + 0),  idesc_mxf8(128, 32, 0, 0, 1, 0), t_sfa_one, t_sfp, chunk ? 1u : 0u);
                    mma_mxf8(tc_p, desc_sw128_k(v0 + 4096),  desc_sw128_k(sp_u + 32), idesc_mxf8(128, 32, 1, 1, 1, 0), t_sfa_one, t_sfp, 1u);
                    mma_mxf8(tc_p, desc_sw128_k(v0 + 8192),  desc_sw128_k(sp_u + 64), idesc_mxf8(128, 32, 2, 2, 1, 0), t_sfa_one, t_sfp, 1u);
                    mma_mxf8(tc_p, desc_sw128_k(v0 + 12288), desc_sw128_k(sp_u + 96), idesc_mxf8(128, 32, 3, 3, 1, 0), t_sfa_one, t_sfp, 1u);
                }
                mma_commit(mbar_u + 8u);
            }
            if (tid == 0) mbar_wait(mbar_u + 8u, ppv);
            ppv ^= 1u;
        }
        __syncthreads();
    }

    float inv_den[32];
    if (warp < 4) {
        #pragma unroll
        for (int h = 0; h < 32; ++h) {
            const float den = sDenom[h];
            inv_den[h] = (den > 0.f) ? (1.f / den) : 0.f;
        }
    }
    const int d_loc = warp * 32 + lane;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        if (warp < 4) {
            uint32_t o0[16], o1[16];
            tmem_ld_x16(warp, tc_o + p * 32u + 0u, o0); tmem_ld_x16(warp, tc_o + p * 32u + 16u, o1);
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            #pragma unroll
            for (int h = 0; h < 16; ++h) {
                const float v0 = __uint_as_float(o0[h]) * inv_den[h];
                const float v1 = __uint_as_float(o1[h]) * inv_den[h + 16];
                if (h0 + h < a.heads && !isfinite(v0)) err |= 4u;
                if (h0 + h + 16 < a.heads && !isfinite(v1)) err |= 4u;
                sOut[h * 128 + d_loc]        = __float2half_rn(v0);
                sOut[(h + 16) * 128 + d_loc] = __float2half_rn(v1);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = tid + u * 256, h = idx >> 4, ch2 = idx & 15;
            if (h0 + h < a.heads) {
                qo_st128_ef(a.context + ((int64_t)row * a.heads + h0 + h) * QO_VALUE + p * 128 + ch2 * 8,
                            *reinterpret_cast<const uint4*>(sOut + h * 128 + ch2 * 8));
            }
        }
        __syncthreads();
    }

    for (int d = 16; d; d >>= 1) err |= __shfl_xor_sync(0xffffffffu, err, d);
    if (lane == 0) sLast[warp] = (int)err;
    __syncthreads();
    if (tid == 0) {
        unsigned e = 0u;
        for (int j = 0; j < 8; ++j) e |= (unsigned)sLast[j];
        if (e) atomicOr(a.error, e);
    }
    if (warp == 0) tmem_dealloc(tbase, 256);
#endif
}

#if G6_KV4
inline cudaError_t run_prepass_mxf8(bool fold, const uint8_t* records, uint8_t* k8, uint8_t* ks, uint8_t* bad, int tokens, int start_key, cudaStream_t stream) {
    const int n_new = tokens - start_key;
    if (n_new <= 0) return cudaSuccess;
    if (fold) prepass_mxf8_kv4<true><<<(n_new + 7) / 8, 256, 0, stream>>>(records, k8, ks, bad, tokens, start_key);
    else      prepass_mxf8_kv4<false><<<(n_new + 7) / 8, 256, 0, stream>>>(records, k8, ks, bad, tokens, start_key);
    return cudaGetLastError();
}
#endif

inline cudaError_t run_mxf8(const Mxf8Args& a, cudaStream_t stream) {
    if (a.rows <= 0 || a.heads <= 0 || a.heads > 64 || a.tokens <= 0 || !a.q || !a.k8 || !a.ks || !a.bad || !a.ids || !a.positions || !a.context || !a.error)
        return cudaErrorInvalidValue;
    static const bool once = []() {
        cudaFuncSetAttribute(core_tc05_mxf8_ws, cudaFuncAttributeMaxDynamicSharedMemorySize, int(QO_MX8_WS_SMEM));
        cudaFuncSetAttribute(core_tc05_mxf8_ws, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        return true;
    }();
    (void)once;
    core_tc05_mxf8_ws<<<dim3(a.rows, (a.heads + 31) / 32), 256, QO_MX8_WS_SMEM, stream>>>(a);
    return cudaGetLastError();
}
'''

IDX_W8_APPEND = r'''
// ============================================================================
// Wave 8 (THOR_TC05_IDX=2): Native FP8 E4M3 tcgen05 kind::f8f6f4 N=256 Indexer
//   - 515 TFLOPS FP8 UMMA (2x FP16 peak), 256 keys/CTA, pipelined double-buffered sA
//   - Zero FP16 key expansion (copies raw 128B E4M3 directly into lower half of p->ikey)
//   - Quantizes w.iq FP16 -> q8 E4M3 + wq = weight * s_q into upper half of p->ikey (0 extra VRAM)
// ============================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1100
__device__ __forceinline__ constexpr uint32_t idesc_f8(int M, int N) {
    return (1u << 4) | ((uint32_t(N >> 3) & 0x3Fu) << 17) | ((uint32_t(M >> 4) & 0x1Fu) << 24);
}
__device__ __forceinline__ void mma_f8(uint32_t tc, uint64_t da, uint64_t db, uint32_t idesc, uint32_t acc) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %4, 0;\n"
                 "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p;\n}"
                 :: "r"(tc), "l"(da), "l"(db), "r"(idesc), "r"(acc) : "memory");
}
__device__ __forceinline__ void idx_st_cs(float* p, float v) {
    asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
}
#endif

__global__ void __launch_bounds__(256) expand_index_rows_f8(
    G6Attn fixed, uint8_t* __restrict__ ikey8, float* __restrict__ scales, int count)
{
    auto a = ga::resolve(fixed);
    const int pos = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (pos >= count) return;
    float s = 0.f;
    const uint8_t* k = pos < a.context ? ga::ik_at(a, pos, s) : nullptr;
    const uint32_t raw = k ? reinterpret_cast<const uint32_t*>(k)[lane] : 0u;
    reinterpret_cast<uint32_t*>(ikey8 + (int64_t)pos * 128)[lane] = raw;
    if (lane == 0) scales[pos] = s;
}

__global__ void __launch_bounds__(256) quant_idx_q_f8(
    int n, const half* __restrict__ q, const float* __restrict__ weight,
    uint8_t* __restrict__ q8, float* __restrict__ wq)
{
    const int idx = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (idx >= n * 32) return;
    const half* src = q + (int64_t)idx * 128;
    const uint2 hv = reinterpret_cast<const uint2*>(src)[lane];
    const half2 a0 = *reinterpret_cast<const half2*>(&hv.x);
    const half2 a1 = *reinterpret_cast<const half2*>(&hv.y);
    const float f0 = __low2float(a0), f1 = __high2float(a0), f2 = __low2float(a1), f3 = __high2float(a1);
    float am = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
    for (int d = 16; d; d >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, d));
    const float sc = (am > 0.f && isfinite(am)) ? (am / 448.f) : 1.f;
    const float inv = (am > 0.f && isfinite(am)) ? (448.f / am) : 0.f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t p0, p1;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p0) : "f"(f0 * inv), "f"(f1 * inv));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p1) : "f"(f2 * inv), "f"(f3 * inv));
    reinterpret_cast<uint32_t*>(q8 + (int64_t)idx * 128)[lane] = uint32_t(p0) | (uint32_t(p1) << 16);
#endif
    if (lane == 0) wq[idx] = weight[idx] * sc;
}

constexpr size_t IDX_TC05_F8_SMEM = 32768 + 2 * 16384 + 256 * 4 + 64; // 66,624 B -> 2 CTAs/SM!

__global__ void __launch_bounds__(128, 2) idx_score_tc05_f8_n256(
    G6Attn a, int start, int n, int RG,
    const uint8_t* __restrict__ q8, const float* __restrict__ wq,
    const uint8_t* __restrict__ k8, const float* __restrict__ scales,
    float* __restrict__ scores)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1100
    extern __shared__ __align__(1024) uint8_t sm[];
    uint8_t* const sB = sm;                                  // 32768 B: 256 keys x 128 B
    uint8_t* const sA = sB + 32768;                          // 2 * 16384 B: double-buffered 4 qrows x 32 heads x 128 B
    float* const sSc = reinterpret_cast<float*>(sA + 32768); // 1024 B: 256 key scales
    uint64_t* const mbar = reinterpret_cast<uint64_t*>(sSc + 256);
    uint32_t* const tbase_p = reinterpret_cast<uint32_t*>(mbar + 2);

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int t0 = blockIdx.x * 256;
    const int rbeg = blockIdx.y * RG, rend = min(n, rbeg + RG);
    const int ng = (rend - rbeg + 3) >> 2;
    if (ng <= 0) return;

    if (tid < 2) mbar_init(smem_u32(mbar + tid), 1);
    if (warp == 0) tmem_alloc(smem_u32(tbase_p), 256);

    const uint32_t sB_u = smem_u32(sB);
    #pragma unroll
    for (int u = 0; u < 16; ++u) {
        const int i = tid + u * 128, kr = i >> 3, ch = i & 7, key = t0 + kr;
        cp16_cg(sB_u + kr * 128u + ((ch ^ (kr & 7)) << 4), k8 + (int64_t)key * 128 + ch * 16, key < a.context);
    }
    sSc[tid]       = (t0 + tid < a.context)       ? __ldg(scales + t0 + tid)       : 0.f;
    sSc[tid + 128] = (t0 + tid + 128 < a.context) ? __ldg(scales + t0 + tid + 128) : 0.f;
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();

    const uint32_t tbase = *tbase_p, mbar_u = smem_u32(mbar);
    const uint64_t db0 = desc_sw128(sB_u), db1 = desc_sw128(sB_u + 16384u);

    auto grp_all_masked = [&](int g) -> bool {
        const int r0 = rbeg + g * 4;
        int mp = -1;
        #pragma unroll
        for (int dr = 0; dr < 4; ++dr) {
            if (r0 + dr < rend) mp = max(mp, __ldg(a.positions + start + r0 + dr));
        }
        return t0 > mp;
    };
    auto fill_masked = [&](int g) {
        const int row = rbeg + g * 4 + warp;
        if (row < rend) {
            float* sr = scores + (int64_t)row * a.context + t0;
            #pragma unroll
            for (int blk = 0; blk < 8; ++blk) {
                if (t0 + blk * 32 + lane < a.context) idx_st_cs(sr + blk * 32 + lane, -INFINITY);
            }
        }
    };
    auto load_q_grp = [&](int g, int sl) {
        const uint32_t sa = smem_u32(sA + sl * 16384);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, m = i >> 3, ch = i & 7;
            const int row = rbeg + g * 4 + (m >> 5), hd = m & 31;
            cp16_cg(sa + m * 128u + ((ch ^ (m & 7)) << 4), q8 + ((int64_t)row * 32 + hd) * 128 + ch * 16, row < rend);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    auto find_next = [&](int from) -> int {
        for (int g = from; g < ng; ++g) {
            if (!grp_all_masked(g)) return g;
            fill_masked(g);
        }
        return -1;
    };

    int cur_g = find_next(0);
    if (cur_g < 0) {
        __syncthreads();
        if (warp == 0) tmem_dealloc(tbase, 256);
        return;
    }

    int sl = 0;
    uint32_t par = 0u;
    load_q_grp(cur_g, sl);
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    while (cur_g >= 0) {
        const int next_g = find_next(cur_g + 1);
        const int nsl = sl ^ 1;
        if (next_g >= 0) load_q_grp(next_g, nsl);

        if (warp == 0 && elect_one()) {
            const uint64_t da = desc_sw128(smem_u32(sA + sl * 16384));
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) mma_f8(tbase,        da + kk * 2, db0 + kk * 2, idesc_f8(128, 128), kk ? 1u : 0u);
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) mma_f8(tbase + 128u, da + kk * 2, db1 + kk * 2, idesc_f8(128, 128), kk ? 1u : 0u);
            mma_commit(mbar_u);
        }
        if (tid == 0) mbar_wait(mbar_u, par);
        par ^= 1u;
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

        const int row = rbeg + cur_g * 4 + warp;
        if (row < rend) {
            const int pos = __ldg(a.positions + start + row);
            float* sr = scores + (int64_t)row * a.context + t0;
            if (t0 > pos) {
                #pragma unroll
                for (int blk = 0; blk < 8; ++blk) {
                    if (t0 + blk * 32 + lane < a.context) idx_st_cs(sr + blk * 32 + lane, -INFINITY);
                }
            } else {
                const float wm = __ldg(wq + (int64_t)row * 32 + lane);
                #pragma unroll
                for (int blk = 0; blk < 8; ++blk) {
                    uint32_t v0[16], v1[16];
                    tmem_ld_x16(warp, tbase + blk * 32u, v0);
                    tmem_ld_x16(warp, tbase + blk * 32u + 16u, v1);
                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                    float x[32];
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        x[i]      = fmaxf(__uint_as_float(v0[i]), 0.f) * wm;
                        x[i + 16] = fmaxf(__uint_as_float(v1[i]), 0.f) * wm;
                    }
                    { const bool hi = (lane & 16) != 0; for (int i = 0; i < 16; ++i) { float s0 = hi ? x[i] : x[i+16], k0 = hi ? x[i+16] : x[i]; x[i] = k0 + __shfl_xor_sync(0xffffffffu, s0, 16); } }
                    { const bool hi = (lane & 8)  != 0; for (int i = 0; i < 8;  ++i) { float s0 = hi ? x[i] : x[i+8],  k0 = hi ? x[i+8]  : x[i]; x[i] = k0 + __shfl_xor_sync(0xffffffffu, s0, 8);  } }
                    { const bool hi = (lane & 4)  != 0; for (int i = 0; i < 4;  ++i) { float s0 = hi ? x[i] : x[i+4],  k0 = hi ? x[i+4]  : x[i]; x[i] = k0 + __shfl_xor_sync(0xffffffffu, s0, 4);  } }
                    { const bool hi = (lane & 2)  != 0; for (int i = 0; i < 2;  ++i) { float s0 = hi ? x[i] : x[i+2],  k0 = hi ? x[i+2]  : x[i]; x[i] = k0 + __shfl_xor_sync(0xffffffffu, s0, 2);  } }
                    const bool hi1 = (lane & 1) != 0;
                    float sum = (hi1 ? x[1] : x[0]) + __shfl_xor_sync(0xffffffffu, hi1 ? x[0] : x[1], 1);
                    const int k_local = blk * 32 + lane;
                    const int key = t0 + k_local;
                    if (key < a.context) {
                        sum *= sSc[k_local];
                        if (key > pos) sum = -INFINITY;
                        else if (!isfinite(sum)) { ga::error(a, 4); sum = -INFINITY; }
                        idx_st_cs(sr + k_local, sum);
                    }
                }
            }
        }
        if (next_g >= 0) asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        cur_g = next_g;
        sl = nsl;
    }
    if (warp == 0) tmem_dealloc(tbase, 256);
#endif
}

inline cudaError_t launch_idx_tc05_f8(
    G6Attn a, int start, int n,
    const half* q, const float* weight, uint8_t* ikey_buf, int cap, const float* scales,
    float* scores, cudaStream_t st)
{
    if (n <= 0 || a.context <= 0) return cudaSuccess;
    static const bool once = []() {
        cudaFuncSetAttribute(idx_score_tc05_f8_n256, cudaFuncAttributeMaxDynamicSharedMemorySize, int(IDX_TC05_F8_SMEM));
        cudaFuncSetAttribute(idx_score_tc05_f8_n256, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        return true;
    }();
    (void)once;
    uint8_t* q8 = ikey_buf + (size_t)cap * 128;
    float* wq = reinterpret_cast<float*>(q8 + (((size_t)n * 32 * 128 + 255) & ~size_t(255)));
    quant_idx_q_f8<<<(n * 32 + 7) / 8, 256, 0, st>>>(n, q, weight, q8, wq);
    auto e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    const int RG = (a.context >= 65536) ? 128 : 64;
    idx_score_tc05_f8_n256<<<dim3((a.context + 255) / 256, (n + RG - 1) / RG), 128, IDX_TC05_F8_SMEM, st>>>(
        a, start, n, RG, q8, wq, ikey_buf, scales, scores);
    return cudaGetLastError();
}
'''

def patch_qo_cuh():
    p = ROOT / "engine/attn/thor_tc05_qo.cuh"
    s = p.read_text()
    if "core_tc05_mxf8_ws" not in s:
        anchor = "inline int enabled() {"
        assert anchor in s, "anchor not found in thor_tc05_qo.cuh"
        s = s.replace(anchor, QO_W8_APPEND + "\n" + anchor, 1)
        p.write_text(s)
        print("Patched thor_tc05_qo.cuh (+core_tc05_mxf8_ws & prepass_mxf8_kv4)")
    else:
        print("thor_tc05_qo.cuh already patched")

def patch_qo_bind():
    p = ROOT / "engine/attn/prefill-qo-bind.cuh"
    s = p.read_text()
    if "last_qo_mode" not in s:
        s = s.replace("    int last_ctx = 0;\n", "    int last_ctx = 0;\n    int last_qo_mode = 0;\n", 1)
    if "enabled() == 3" not in s:
        old = """        if (gqob::thor_tc05_qo::enabled() == 1 && ga::kv4_fold()) {
            gqi::prof_tick(st, 1);
            gqob::thor_tc05_qo::Kv4Args ka{p->q, (const uint8_t*)b->args.mla_cache, s->ids, s->positions, p->ctxh, err, R, H, s->context};
            e = gqob::thor_tc05_qo::run_kv4(ka, st);
        } else {"""
        new = """        if (gqob::thor_tc05_qo::enabled() == 3) {
            uint8_t* k8 = (uint8_t*)p->table;
            uint8_t* ks = k8 + (size_t)p->cap * 640;
            int k0 = 0;
            if (p->w->last_qo_mode == 3 && p->w->last_mla_cache == b->args.mla_cache && s->context >= p->w->last_ctx && (s->context - p->w->last_ctx) <= 4096) {
                k0 = p->w->last_ctx;
            }
            e = gqob::thor_tc05_qo::run_prepass_mxf8(ga::kv4_fold(), (const uint8_t*)b->args.mla_cache, k8, ks, p->bad, s->context, k0, st);
            p->w->last_mla_cache = b->args.mla_cache;
            p->w->last_ctx = s->context;
            p->w->last_qo_mode = 3;
            if (e != cudaSuccess) return int(e);
            gqi::prof_tick(st, 1);
            gqob::thor_tc05_qo::Mxf8Args ma{p->q, k8, ks, p->bad, s->ids, s->positions, p->ctxh, err, R, H, s->context};
            e = gqob::thor_tc05_qo::run_mxf8(ma, st);
        } else if (gqob::thor_tc05_qo::enabled() == 1 && ga::kv4_fold()) {
            gqi::prof_tick(st, 1);
            gqob::thor_tc05_qo::Kv4Args ka{p->q, (const uint8_t*)b->args.mla_cache, s->ids, s->positions, p->ctxh, err, R, H, s->context};
            e = gqob::thor_tc05_qo::run_kv4(ka, st);
        } else {"""
        assert old in s, "old block not found in prefill-qo-bind.cuh"
        s = s.replace(old, new, 1)
        s = s.replace(
            "            if (p->w->last_mla_cache == b->args.mla_cache && s->context >= p->w->last_ctx && (s->context - p->w->last_ctx) <= 4096) {",
            "            if (p->w->last_qo_mode == 2 && p->w->last_mla_cache == b->args.mla_cache && s->context >= p->w->last_ctx && (s->context - p->w->last_ctx) <= 4096) {",
            1,
        )
        s = s.replace(
            "            p->w->last_ctx = s->context;\n        } else if (ga::kv4_fold()) {",
            "            p->w->last_ctx = s->context;\n            p->w->last_qo_mode = 2;\n        } else if (ga::kv4_fold()) {",
            1,
        )
        p.write_text(s)
        print("Patched prefill-qo-bind.cuh (+THOR_TC05_QO=3)")
    else:
        print("prefill-qo-bind.cuh already patched")

def patch_idx_cuh():
    p = ROOT / "engine/attn/thor_tc05_idx.cuh"
    s = p.read_text()
    if "idx_score_tc05_f8_n256" not in s:
        s = s.replace(
            "v = (e && e[0] == '1') ? 1 : 0;",
            "v = (e && e[0]) ? std::atoi(e) : 0;",
            1,
        )
        anchor = "inline int enabled() {"
        assert anchor in s, "anchor not found in thor_tc05_idx.cuh"
        s = s.replace(anchor, IDX_W8_APPEND + "\n" + anchor, 1)
        p.write_text(s)
        print("Patched thor_tc05_idx.cuh (+THOR_TC05_IDX=2 FP8 N=256)")
    else:
        print("thor_tc05_idx.cuh already patched")

def patch_idx_team_rows():
    p = ROOT / "engine/attn/prefill-index-team-rows.cuh"
    s = p.read_text()
    if "expand_index_rows_f8" not in s:
        old = """    const bool opt=knob::pf_attn_opt();
    if(opt)pf_attn_opt::expand_index_rows_opt<<<(expanded+7)/8,256,0,st>>>(a,p->ikey,p->kscale,expanded);
    else gp::expand_index_rows<<<(expanded+7)/8,256,0,st>>>(a,p->ikey,p->kscale,expanded);
    for(int start=0;start<a.rows;start+=p->R){int n=std::min(p->R,a.rows-start);
        ga::prep_index<<<dim3(n,32),128,0,st>>>(a,start,w.iq,w.weights);
#if defined(PF_ISGRT) && PF_ISGRT
        const bool clean=!opt&&gp::isg_clean(a);
        if(opt){auto e=pf_attn_opt::launch_idx_n64(a,start,n,w.iq,w.weights,p->ikey,p->kscale,w.si,st);if(e!=cudaSuccess)return int(e);}
        else if(clean){auto e=gp::launch_index_scores_rg_clean(a,start,n,w.iq,w.weights,p->ikey,p->kscale,w.si,w.histogram,st);if(e!=cudaSuccess)return int(e);}
        else gp::launch_index_scores_rg(a,start,n,w.iq,w.weights,p->ikey,p->kscale,w.si,w.ii,st);
#else
        const bool clean=false;
        if(opt){auto e=pf_attn_opt::launch_idx_n64(a,start,n,w.iq,w.weights,p->ikey,p->kscale,w.si,st);if(e!=cudaSuccess)return int(e);}"""
        new = """    const bool opt=knob::pf_attn_opt();
    const bool idx_f8=opt && pf_attn_opt::thor_tc05_idx::enabled()==2 && ((size_t)p->cap*128 >= (size_t)p->R*32*132 + 512);
    if(idx_f8)pf_attn_opt::thor_tc05_idx::expand_index_rows_f8<<<(expanded+7)/8,256,0,st>>>(a,(uint8_t*)p->ikey,p->kscale,expanded);
    else if(opt)pf_attn_opt::expand_index_rows_opt<<<(expanded+7)/8,256,0,st>>>(a,p->ikey,p->kscale,expanded);
    else gp::expand_index_rows<<<(expanded+7)/8,256,0,st>>>(a,p->ikey,p->kscale,expanded);
    for(int start=0;start<a.rows;start+=p->R){int n=std::min(p->R,a.rows-start);
        ga::prep_index<<<dim3(n,32),128,0,st>>>(a,start,w.iq,w.weights);
#if defined(PF_ISGRT) && PF_ISGRT
        const bool clean=!opt&&gp::isg_clean(a);
        if(idx_f8){auto e=pf_attn_opt::thor_tc05_idx::launch_idx_tc05_f8(a,start,n,w.iq,w.weights,(uint8_t*)p->ikey,p->cap,p->kscale,w.si,st);if(e!=cudaSuccess)return int(e);}
        else if(opt){auto e=pf_attn_opt::launch_idx_n64(a,start,n,w.iq,w.weights,p->ikey,p->kscale,w.si,st);if(e!=cudaSuccess)return int(e);}
        else if(clean){auto e=gp::launch_index_scores_rg_clean(a,start,n,w.iq,w.weights,p->ikey,p->kscale,w.si,w.histogram,st);if(e!=cudaSuccess)return int(e);}
        else gp::launch_index_scores_rg(a,start,n,w.iq,w.weights,p->ikey,p->kscale,w.si,w.ii,st);
#else
        const bool clean=false;
        if(idx_f8){auto e=pf_attn_opt::thor_tc05_idx::launch_idx_tc05_f8(a,start,n,w.iq,w.weights,(uint8_t*)p->ikey,p->cap,p->kscale,w.si,st);if(e!=cudaSuccess)return int(e);}
        else if(opt){auto e=pf_attn_opt::launch_idx_n64(a,start,n,w.iq,w.weights,p->ikey,p->kscale,w.si,st);if(e!=cudaSuccess)return int(e);}"""
        assert old in s, "old block not found in prefill-index-team-rows.cuh"
        s = s.replace(old, new, 1)
        p.write_text(s)
        print("Patched prefill-index-team-rows.cuh (+THOR_TC05_IDX=2)")
    else:
        print("prefill-index-team-rows.cuh already patched")

def patch_wt_cuh():
    p = ROOT / "engine/kernels/thor_tc05_wt.cuh"
    s = p.read_text()
    if "constexpr int FC2T_G_PER_CTA = 2;" in s:
        s = s.replace("constexpr int FC2T_G_PER_CTA = 2;", "constexpr int FC2T_G_PER_CTA = 8;", 1)
        p.write_text(s)
        print("Patched thor_tc05_wt.cuh (FC2T_G_PER_CTA = 8)")
    elif "constexpr int FC2T_G_PER_CTA = 8;" in s:
        print("thor_tc05_wt.cuh already has FC2T_G_PER_CTA = 8")
    else:
        raise RuntimeError("FC2T_G_PER_CTA not found in thor_tc05_wt.cuh")

def patch_cp_pf_race():
    p = ROOT / "engine/runtime/prefill.cuh"
    s = p.read_text()
    old = "    G6RT_CK(cudaStreamWaitEvent(st, n.done[k], 0));    // my previous use of pool k (g - 2) is over (both lanes)\n"
    new = (
        "    G6RT_CK(cudaStreamWaitEvent(st, n.done[k], 0));    // my previous use of pool k (g - 2) is over (both lanes)\n"
        "    if (g >= 2) k_cp_pf_wait<<<1, 32, 0, st>>>(n.bd, 2 + k, g - 1, 0x63000c00u);  // peers finished pool k (g - 2) before local overwrite\n"
    )
    if "peers finished pool k (g - 2)" not in s:
        assert old in s, "cp_pf_begin anchor not found in prefill.cuh"
        s = s.replace(old, new, 1)
        p.write_text(s)
        print("Patched prefill.cuh (+cp_pf_begin peer wait before pool reuse)")
    else:
        print("prefill.cuh already patched")

if __name__ == "__main__":
    patch_qo_cuh()
    patch_qo_bind()
    patch_idx_cuh()
    patch_idx_team_rows()
    patch_wt_cuh()
    patch_cp_pf_race()
    print("Wave 8 patches applied cleanly!")
