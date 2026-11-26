// Native Jetson AGX Thor (sm_110a) 5th-Gen tcgen05 MXFP8 continuous-TMEM UMMA kernels for GLM-5.3 MoE prefill (fc1t + fc2t).
// Wave 5b upgraded (2 CTAs/SM on Thor 228 KB SMEM & 512 TMEM cols!):
//   - k_pf_fc1t_tc05: 256 threads, 2 CTAs/SM (99.3 KB SMEM, 256 TMEM cols), 3-stage sA+sB, 1 matrix (bm=b*2+mat) per CTA -> 16.36 ms/L (-12% vs W4!)
//   - k_pf_fc2t_tc05: 256 threads, 2 CTAs/SM (98.8 KB SMEM, 256 TMEM cols), persistent over G_PER_CTA=12 groups, caches ALL nb (<=4)
//     blocks of A.x2 (64 KB) in sA + t_sfa[0..3] ONCE per CTA, 2-stage sB (32 KB, aliasing 32 KB sZ in epilogue so sA stays intact!) -> 2.57x faster (6.01 ms vs 15.43 ms)!
//   - Controlled by env THOR_TC05_WT (0=off, 1=both fc1t+fc2t, 2=fc1t only, 4=fc2t only) and THOR_TC05_WT_MINM (default 16).
#pragma once

namespace thor_tc05_wt
{

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1100
__device__ __forceinline__ void tmem_ld_x16(uint32_t row_grp, uint32_t tcol, uint32_t (&r)[16])
{
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                   "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15])
                 : "r"(((32u * row_grp) << 16) | tcol) : "memory");
}

__device__ __forceinline__ uint4 pack_h8_u32(const uint32_t* v)
{
    return make_uint4(
        pack_h2(__uint_as_float(v[0]), __uint_as_float(v[1])),
        pack_h2(__uint_as_float(v[2]), __uint_as_float(v[3])),
        pack_h2(__uint_as_float(v[4]), __uint_as_float(v[5])),
        pack_h2(__uint_as_float(v[6]), __uint_as_float(v[7])));
}

__device__ __forceinline__ void split_scale_fast(__half vh, __half2& ms2, __half2& a_sc, __half2& b_sc, uint32_t& sfb4)
{
    const uint16_t h = __half_as_ushort(vh);
    const int exp5 = (h >> 10) & 31;
    if (exp5 > 0 && exp5 < 31)
    {
        const __half ms_h = __ushort_as_half(static_cast<uint16_t>((h & 0x83FFu) | 0x4800u));
        ms2 = __half2half2(ms_h);
        a_sc = __hmul2(as_h2(0x1eee1eeeu), ms2);
        b_sc = __hmul2(as_h2(0xc931c931u), ms2);
        const uint32_t u = static_cast<uint32_t>(109 + exp5);
        sfb4 = u | (u << 8) | (u << 16) | (u << 24);
    }
    else
    {
        const float sc = __half2float(vh);
        if (sc == 0.0f)
        {
            ms2 = __float2half2_rn(0.0f);
            a_sc = ms2;
            b_sc = ms2;
            sfb4 = 0x7f7f7f7fu;
        }
        else
        {
            int e = 0;
            float ms = frexpf(sc, &e) * 16.0f;
            int eb = 127 + e - 4;
            if (eb < 0) { ms = ldexpf(ms, eb); eb = 0; }
            else if (eb > 254) { ms = ldexpf(ms, eb - 254); eb = 254; }
            ms2 = __float2half2_rn(ms);
            a_sc = __hmul2(as_h2(0x1eee1eeeu), ms2);
            b_sc = __hmul2(as_h2(0xc931c931u), ms2);
            const uint32_t u = static_cast<uint32_t>(eb) & 0xffu;
            sfb4 = u | (u << 8) | (u << 16) | (u << 24);
        }
    }
}

__device__ __forceinline__ uint16_t tr3_mul1_e4x2_sc(u32 w0, u32 w1, __half2 a_sc, __half2 b_sc)
{
    const u32 s0 = __dp4a(w0 * 0x83DCD12Du, 0x01010101u, 0x6400u);
    const u32 s1 = __dp4a(w1 * 0x83DCD12Du, 0x01010101u, 0x6400u);
    const __half2 v = __hfma2(as_h2(__byte_perm(s0, s1, 0x5410)), a_sc, b_sc);
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(as_u32(v)));
    return r;
}

__device__ __forceinline__ uint16_t h2_sc_to_e4x2(u32 h2u, __half2 ms2)
{
    const __half2 v = __hmul2(as_h2(h2u), ms2);
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(as_u32(v)));
    return r;
}

template <int CB>
__device__ __forceinline__ void decode_k4_e4_sc(u32 lo, u32 hi, __half2 ms2, __half2 a_sc, __half2 b_sc,
                                                uint16_t (&e0)[2], uint16_t (&e1)[2])
{
    if constexpr (CB == TR3_MUL1)
    {
        const u32 s0 = __funnelshift_r(lo, hi, 28) & 0xffffu;
        const u32 s1 = __funnelshift_r(lo, hi, 24) & 0xffffu;
        const u32 s2 = __funnelshift_r(lo, hi, 20) & 0xffffu;
        const u32 s3 = lo >> 16;
        const u32 s4 = (lo >> 12) & 0xffffu;
        const u32 s5 = (lo >> 8) & 0xffffu;
        const u32 s6 = (lo >> 4) & 0xffffu;
        const u32 s7 = lo & 0xffffu;
        e0[0] = tr3_mul1_e4x2_sc(s0, s1, a_sc, b_sc);
        e0[1] = tr3_mul1_e4x2_sc(s2, s3, a_sc, b_sc);
        e1[0] = tr3_mul1_e4x2_sc(s4, s5, a_sc, b_sc);
        e1[1] = tr3_mul1_e4x2_sc(s6, s7, a_sc, b_sc);
    }
    else
    {
        u32 f0[2], f1[2];
        Tr3Lane<4, false, CB>::decode_m((static_cast<u64>(hi) << 32) | lo, 28, f0, f1);
        e0[0] = h2_sc_to_e4x2(f0[0], ms2);
        e0[1] = h2_sc_to_e4x2(f0[1], ms2);
        e1[0] = h2_sc_to_e4x2(f1[0], ms2);
        e1[1] = h2_sc_to_e4x2(f1[1], ms2);
    }
}

template <int CB>
__device__ __forceinline__ void decode_k3_e4_sc(u32 lo, u32 hi, __half2 ms2, __half2 a_sc, __half2 b_sc,
                                                uint16_t (&e0)[2], uint16_t (&e1)[2])
{
    const u64 m = (static_cast<u64>(hi) << 24) | lo;
    if constexpr (CB == TR3_MUL1)
    {
        const u32 s0 = static_cast<u32>(m >> 21) & 0xffffu;
        const u32 s1 = static_cast<u32>(m >> 18) & 0xffffu;
        const u32 s2 = static_cast<u32>(m >> 15) & 0xffffu;
        const u32 s3 = static_cast<u32>(m >> 12) & 0xffffu;
        const u32 s4 = static_cast<u32>(m >> 9) & 0xffffu;
        const u32 s5 = static_cast<u32>(m >> 6) & 0xffffu;
        const u32 s6 = static_cast<u32>(m >> 3) & 0xffffu;
        const u32 s7 = static_cast<u32>(m) & 0xffffu;
        e0[0] = tr3_mul1_e4x2_sc(s0, s1, a_sc, b_sc);
        e0[1] = tr3_mul1_e4x2_sc(s2, s3, a_sc, b_sc);
        e1[0] = tr3_mul1_e4x2_sc(s4, s5, a_sc, b_sc);
        e1[1] = tr3_mul1_e4x2_sc(s6, s7, a_sc, b_sc);
    }
    else
    {
        u32 f0[2], f1[2];
        Tr3Lane<3, false, CB>::decode_m(m, 21, f0, f1);
        e0[0] = h2_sc_to_e4x2(f0[0], ms2);
        e0[1] = h2_sc_to_e4x2(f0[1], ms2);
        e1[0] = h2_sc_to_e4x2(f1[0], ms2);
        e1[1] = h2_sc_to_e4x2(f1[1], ms2);
    }
}
#endif

// Wave 5b fc1t (2 CTAs/SM!): 3 stages x (16KB sA + 16KB sB) + 512B sRow + 128B ctrl = 98,944 B <= 114 KB!
constexpr size_t FC1T_TC05_SMEM = 6 * 16384 + 128 * 4 + 128;
// Wave 5b fc2t persistent (2 CTAs/SM!): EB (<=4) x 16KB sA (cached ONCE!) + 2 x 16KB sB (aliases 32KB sZ in epilogue!) + 128B ctrl = 98,432 B <= 114 KB!
constexpr int FC2T_G_PER_CTA = 12;
constexpr size_t FC2T_TC05_SMEM = 4 * 16384 + 2 * 16384 + 128;

// 2-CTA/SM Continuous-TMEM MXFP8 tcgen05 MoE fc1t (Wave 5b): 256 threads, 1 matrix (bm = b*2 + mat) per CTA.
template <int EB, int CB>
__global__ void __launch_bounds__(256, 2) k_pf_fc1t_tc05(Expert A)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1100
    if (static_cast<int>(blockIdx.y) >= *A.n_wtiles) return;
    const int* w = A.wtiles + static_cast<size_t>(blockIdx.y) * 3;
    const long long* tr = A.t_tab + static_cast<size_t>(w[0]) * 6;
    const int bm = static_cast<int>(blockIdx.x);
    const int b = bm >> 1;
    if (b >= static_cast<int>(tr[3])) return;
    const int r0 = w[1], rows = w[2];
    if (rows <= 0) return;

    constexpr int NB = HID / 128;
    constexpr size_t WG3 = static_cast<size_t>(2048) * 3;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, prev_lane = (lane + 31) & 31;
    const int c_lane = lane & 3, r_lane = lane >> 2;

    extern __shared__ __align__(1024) uint8_t sm[];
    uint8_t* const sA = sm;
    uint8_t* const sB = sA + 3 * 16384;
    int* const sRow = reinterpret_cast<int*>(sB + 3 * 16384);
    uint64_t* const mbar = reinterpret_cast<uint64_t*>(sRow + 128);
    uint32_t* const tbase_p = reinterpret_cast<uint32_t*>(mbar + 3);

    if (t < 128) sRow[t] = (t < rows) ? A.rr_row[r0 + t] : -1;
    if (t < 3) thor_tc05::mbar_init(thor_tc05::smem_u32(mbar + t), 1);
    if (warp == 0) thor_tc05::tmem_alloc(thor_tc05::smem_u32(tbase_p), 256);
    __syncthreads();

    const uint32_t tbase = *tbase_p;
    const uint32_t tc = tbase;
    const uint32_t mbar_u = thor_tc05::smem_u32(mbar);
    const uint32_t sa_u = thor_tc05::smem_u32(sA);
    const uint32_t sb_u = thor_tc05::smem_u32(sB);

    const int a_r0 = t >> 2, a_r1 = a_r0 + 64, a_qtr = t & 3;
    const int my_ar0 = sRow[a_r0], my_ar1 = sRow[a_r1];
    const uint8_t* const ab0 = (my_ar0 >= 0) ? (A.hq8 + static_cast<size_t>(my_ar0) * HID + a_qtr * 32) : nullptr;
    const uint8_t* const ab1 = (my_ar1 >= 0) ? (A.hq8 + static_cast<size_t>(my_ar1) * HID + a_qtr * 32) : nullptr;

    const uint8_t* mw_my = nullptr;
    const int kbits_my = tr3_fc1_unit(A.t_fc1, A.t_ptab, A.t_kmix, w[0], tr, bm, mw_my);
    const __half* const vb_my = A.t_v1b + (static_cast<size_t>(tr[2]) * 2 + bm) * NB;
    const int sf_r0 = sRow[lane], sf_r1 = sRow[32 + lane], sf_r2 = sRow[64 + lane], sf_r3 = sRow[96 + lane];

    uint4 nw0 = make_uint4(0u, 0u, 0u, 0u), nw1 = make_uint4(0u, 0u, 0u, 0u);
    u64 nw3[3] = {0, 0, 0};
    if (kbits_my == 4)
    {
        const uint8_t* gp = mw_my + warp * 1024 + lane * 16;
        nw0 = tr4w_ld128_p256(gp);
        nw1 = tr4w_ld128_p256(gp + 512);
    }
    else
    {
        const uint8_t* gp = mw_my + warp * 256 + lane * 8;
        #pragma unroll
        for (int n = 0; n < trw_nw<3>(); ++n) nw3[n] = tr4w_ld64_ef(gp + n * 2048);
    }
    uint4 na0 = make_uint4(0u, 0u, 0u, 0u), na1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 na2 = make_uint4(0u, 0u, 0u, 0u), na3 = make_uint4(0u, 0u, 0u, 0u);
    if (ab0) { na0 = __ldg(reinterpret_cast<const uint4*>(ab0)); na1 = __ldg(reinterpret_cast<const uint4*>(ab0 + 16)); }
    if (ab1) { na2 = __ldg(reinterpret_cast<const uint4*>(ab1)); na3 = __ldg(reinterpret_cast<const uint4*>(ab1 + 16)); }

    const int col0 = warp * 16 + r_lane, col1 = col0 + 8;

    auto decode_store = [&](int kb, int stg) {
        const uint4 cw0 = nw0, cw1 = nw1, ca0 = na0, ca1 = na1, ca2 = na2, ca3 = na3;
        const u64 cw3[3] = {nw3[0], nw3[1], nw3[2]};
        if (kb + 1 < NB)
        {
            if (kbits_my == 4)
            {
                const uint8_t* gp = mw_my + static_cast<size_t>(kb + 1) * TR4W_GROUP + warp * 1024 + lane * 16;
                nw0 = tr4w_ld128_p256(gp);
                nw1 = tr4w_ld128_p256(gp + 512);
            }
            else
            {
                const uint8_t* gp = mw_my + static_cast<size_t>(kb + 1) * WG3 + warp * 256 + lane * 8;
                #pragma unroll
                for (int n = 0; n < trw_nw<3>(); ++n) nw3[n] = tr4w_ld64_ef(gp + n * 2048);
            }
            if (ab0)
            {
                const uint8_t* ap = ab0 + (kb + 1) * 128;
                na0 = __ldg(reinterpret_cast<const uint4*>(ap));
                na1 = __ldg(reinterpret_cast<const uint4*>(ap + 16));
            }
            if (ab1)
            {
                const uint8_t* ap = ab1 + (kb + 1) * 128;
                na2 = __ldg(reinterpret_cast<const uint4*>(ap));
                na3 = __ldg(reinterpret_cast<const uint4*>(ap + 16));
            }
        }

        __half2 ms2, a_sc, b_sc;
        uint32_t sfb_my;
        split_scale_fast(vb_my[kb], ms2, a_sc, b_sc, sfb_my);

        uint8_t* dstA = sA + stg * 16384;
        const int gch0 = a_qtr * 2;
        *reinterpret_cast<uint4*>(dstA + a_r0 * 128 + ((gch0       ^ (a_r0 & 7)) << 4)) = ca0;
        *reinterpret_cast<uint4*>(dstA + a_r0 * 128 + (((gch0 + 1) ^ (a_r0 & 7)) << 4)) = ca1;
        *reinterpret_cast<uint4*>(dstA + a_r1 * 128 + ((gch0       ^ (a_r1 & 7)) << 4)) = ca2;
        *reinterpret_cast<uint4*>(dstA + a_r1 * 128 + (((gch0 + 1) ^ (a_r1 & 7)) << 4)) = ca3;

        if (warp < 4)
        {
            const uint32_t sf0 = (sf_r0 >= 0) ? __ldg(reinterpret_cast<const uint32_t*>(A.hs8 + static_cast<size_t>(sf_r0) * (HID / 32) + kb * 4)) : 0x7f7f7f7fu;
            const uint32_t sf1 = (sf_r1 >= 0) ? __ldg(reinterpret_cast<const uint32_t*>(A.hs8 + static_cast<size_t>(sf_r1) * (HID / 32) + kb * 4)) : 0x7f7f7f7fu;
            const uint32_t sf2 = (sf_r2 >= 0) ? __ldg(reinterpret_cast<const uint32_t*>(A.hs8 + static_cast<size_t>(sf_r2) * (HID / 32) + kb * 4)) : 0x7f7f7f7fu;
            const uint32_t sf3 = (sf_r3 >= 0) ? __ldg(reinterpret_cast<const uint32_t*>(A.hs8 + static_cast<size_t>(sf_r3) * (HID / 32) + kb * 4)) : 0x7f7f7f7fu;
            const uint32_t tb = tbase + 128u + stg * 8u;
            thor_tc05::tmem_st_x4(warp, tb + 0u, sf0, sf1, sf2, sf3);
            thor_tc05::tmem_st_x4(warp, tb + 4u, sfb_my, sfb_my, sfb_my, sfb_my);
        }

        uint8_t* dstB = sB + stg * 16384;
        if (kbits_my == 4)
        {
            const u32 w8[8] = {cw0.x, cw0.y, cw0.z, cw0.w, cw1.x, cw1.y, cw1.z, cw1.w};
            #pragma unroll
            for (int q = 0; q < 4; ++q)
            {
                const u32 c0 = w8[2 * q], c1 = w8[2 * q + 1];
                const u32 b0 = __shfl_sync(0xffffffffu, c0, prev_lane);
                const u32 b1 = __shfl_sync(0xffffffffu, c1, prev_lane);
                uint16_t p0[2], p1[2], q0[2], q1[2];
                decode_k4_e4_sc<CB>(c0, b0, ms2, a_sc, b_sc, p0, p1);
                decode_k4_e4_sc<CB>(c1, b1, ms2, a_sc, b_sc, q0, q1);
                *reinterpret_cast<u32*>(dstB + col0 * 128 + (((q * 2)     ^ (col0 & 7)) << 4) + c_lane * 4) = u32(p0[0]) | (u32(q0[0]) << 16);
                *reinterpret_cast<u32*>(dstB + col0 * 128 + (((q * 2 + 1) ^ (col0 & 7)) << 4) + c_lane * 4) = u32(p0[1]) | (u32(q0[1]) << 16);
                *reinterpret_cast<u32*>(dstB + col1 * 128 + (((q * 2)     ^ (col1 & 7)) << 4) + c_lane * 4) = u32(p1[0]) | (u32(q1[0]) << 16);
                *reinterpret_cast<u32*>(dstB + col1 * 128 + (((q * 2 + 1) ^ (col1 & 7)) << 4) + c_lane * 4) = u32(p1[1]) | (u32(q1[1]) << 16);
            }
        }
        else
        {
            #pragma unroll
            for (int q = 0; q < 4; ++q)
            {
                const u32 c0 = trw_chunk<3>(cw3, 2 * q), c1 = trw_chunk<3>(cw3, 2 * q + 1);
                const u32 b0 = __shfl_sync(0xffffffffu, c0, prev_lane);
                const u32 b1 = __shfl_sync(0xffffffffu, c1, prev_lane);
                uint16_t p0[2], p1[2], q0[2], q1[2];
                decode_k3_e4_sc<CB>(c0, b0, ms2, a_sc, b_sc, p0, p1);
                decode_k3_e4_sc<CB>(c1, b1, ms2, a_sc, b_sc, q0, q1);
                *reinterpret_cast<u32*>(dstB + col0 * 128 + (((q * 2)     ^ (col0 & 7)) << 4) + c_lane * 4) = u32(p0[0]) | (u32(q0[0]) << 16);
                *reinterpret_cast<u32*>(dstB + col0 * 128 + (((q * 2 + 1) ^ (col0 & 7)) << 4) + c_lane * 4) = u32(p0[1]) | (u32(q0[1]) << 16);
                *reinterpret_cast<u32*>(dstB + col1 * 128 + (((q * 2)     ^ (col1 & 7)) << 4) + c_lane * 4) = u32(p1[0]) | (u32(q1[0]) << 16);
                *reinterpret_cast<u32*>(dstB + col1 * 128 + (((q * 2 + 1) ^ (col1 & 7)) << 4) + c_lane * 4) = u32(p1[1]) | (u32(q1[1]) << 16);
            }
        }
        if (warp < 4) asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    };

    decode_store(0, 0);
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    uint32_t par[3] = {0u, 0u, 0u};
    bool pend[3] = {false, false, false};
    auto wait_s = [&](int s) {
        if (pend[s])
        {
            if (t == 0) thor_tc05::mbar_wait(mbar_u + s * 8u, par[s]);
            par[s] ^= 1u;
            pend[s] = false;
        }
    };
    for (int kb = 0; kb < NB; ++kb)
    {
        const int stg = kb % 3, nstg = (kb + 1) % 3;
        const uint32_t t_sfa = tbase + 128u + stg * 8u;
        const uint32_t t_sfb = t_sfa + 4u;
        if (warp == 0 && thor_tc05::elect_one())
        {
            const uint32_t a0 = sa_u + stg * 16384u;
            const uint32_t b0 = sb_u + stg * 16384u;
            const uint32_t acc = kb ? 1u : 0u;
            thor_tc05::mma_mxf8(tc, thor_tc05::desc_sw128(a0),      thor_tc05::desc_sw128(b0),      thor_tc05::idesc_mxf8(128, 128, 0, 0), t_sfa, t_sfb, acc);
            thor_tc05::mma_mxf8(tc, thor_tc05::desc_sw128(a0 + 32), thor_tc05::desc_sw128(b0 + 32), thor_tc05::idesc_mxf8(128, 128, 1, 1), t_sfa, t_sfb, 1u);
            thor_tc05::mma_mxf8(tc, thor_tc05::desc_sw128(a0 + 64), thor_tc05::desc_sw128(b0 + 64), thor_tc05::idesc_mxf8(128, 128, 2, 2), t_sfa, t_sfb, 1u);
            thor_tc05::mma_mxf8(tc, thor_tc05::desc_sw128(a0 + 96), thor_tc05::desc_sw128(b0 + 96), thor_tc05::idesc_mxf8(128, 128, 3, 3), t_sfa, t_sfb, 1u);
            thor_tc05::mma_commit(mbar_u + stg * 8u);
        }
        pend[stg] = true;
        if (kb + 1 < NB)
        {
            decode_store(kb + 1, nstg);
            if (kb + 2 < NB) wait_s((kb + 2) % 3);
            __syncthreads();
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        }
    }
    wait_s(0); wait_s(1); wait_s(2);
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    const uint32_t rg = warp & 3;
    const uint32_t half_c = warp >> 2;
    const int row = rg * 32 + lane;
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub)
    {
        const uint32_t blk = half_c * 2u + sub;
        uint32_t g0[16], g1[16];
        tmem_ld_x16(rg, tc + blk * 32u,       g0);
        tmem_ld_x16(rg, tc + blk * 32u + 16u, g1);
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
        if (row < rows)
        {
            __half* og = A.z1 + (static_cast<size_t>(r0 + row) * (2 * EB) + bm) * 128 + blk * 32;
            *reinterpret_cast<uint4*>(og + 0)  = pack_h8_u32(g0);
            *reinterpret_cast<uint4*>(og + 8)  = pack_h8_u32(g0 + 8);
            *reinterpret_cast<uint4*>(og + 16) = pack_h8_u32(g1);
            *reinterpret_cast<uint4*>(og + 24) = pack_h8_u32(g1 + 8);
        }
    }
    __syncthreads();
    if (warp == 0) thor_tc05::tmem_dealloc(tbase, 256);
#endif
}

// 2-CTA/SM Continuous-TMEM MXFP8 tcgen05 MoE fc2t (Wave 5b): 256 threads, persistent over FC2T_G_PER_CTA=12 groups!
// Caches ALL nb (<=4) blocks of A.x2 (64 KB) in sA + t_sfa[0..3] ONCE per CTA, uses 2-stage sB (32 KB, aliasing 32 KB sZ
// in epilogue so sA stays intact!) -> 98.4 KB SMEM <= 114 KB, 256 TMEM cols -> 2 CTAs/SM (2.57x faster!).
template <int EB, int CB>
__global__ void __launch_bounds__(256, 2) k_pf_fc2t_tc05(Expert A)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1100
    static_assert(EB <= 4, "k_pf_fc2t_tc05 persistent sA assumes EB <= 4");
    const int nwt = *A.n_wtiles;
    if (static_cast<int>(blockIdx.x) >= nwt) return;
    const int g_blk = static_cast<int>(blockIdx.y);
    const int g0 = g_blk * FC2T_G_PER_CTA;
    const int g_end = min(HID / 128, g0 + FC2T_G_PER_CTA);
    const int wt = (g_blk & 1) ? (nwt - 1 - static_cast<int>(blockIdx.x)) : static_cast<int>(blockIdx.x);
    const int* w = A.wtiles + static_cast<size_t>(wt) * 3;
    const long long* tr = A.t_tab + static_cast<size_t>(w[0]) * 6;
    const int r0 = w[1], rows = w[2];
    if (rows <= 0) return;
    const int nb = static_cast<int>(tr[3]);
    const int bits = static_cast<int>(tr[4]);
    const int pe = static_cast<int>(w[0]);
    const int nmb = (rows + 15) / 16;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, prev_lane = (lane + 31) & 31;
    const int c_lane = lane & 3, r_lane = lane >> 2;

    extern __shared__ __align__(1024) uint8_t sm[];
    uint8_t* const sA = sm;                    // 4 * 16384 = 65,536 B (cached ONCE, NEVER overwritten!)
    uint8_t* const sB = sA + 4 * 16384;        // 2 * 16384 = 32,768 B (aliases sZ 32 KB in epilogue!)
    uint64_t* const mbar = reinterpret_cast<uint64_t*>(sB + 2 * 16384);
    uint32_t* const tbase_p = reinterpret_cast<uint32_t*>(mbar + 2);

    if (t < 2) thor_tc05::mbar_init(thor_tc05::smem_u32(mbar + t), 1);
    if (warp == 0) thor_tc05::tmem_alloc(thor_tc05::smem_u32(tbase_p), 256);
    __syncthreads();

    const uint32_t tbase = *tbase_p;
    const uint32_t tc = tbase;
    const uint32_t t_sfa_base = tbase + 128u;  // 16 cols (4 blocks x 4 cols)
    const uint32_t t_sfb_base = tbase + 144u;  // 8 cols (2 stages x 4 cols)
    const uint32_t mbar_u = thor_tc05::smem_u32(mbar);
    const uint32_t sa_u = thor_tc05::smem_u32(sA);
    const uint32_t sb_u = thor_tc05::smem_u32(sB);
    const uint8_t* const xsrc = A.x2 + static_cast<size_t>(wt) * WT_NM * EB * 4 * REC;

    // Load ALL nb blocks of A.x2 into sA + t_sfa_base ONCE for all G in [g0, g_end)!
    for (int b = 0; b < nb; ++b)
    {
        uint8_t* dstA = sA + b * 16384;
        #pragma unroll
        for (int it = 0; it < 4; ++it)
        {
            const int idx = warp * 4 + it;
            const int mb = idx >> 2, q = idx & 3;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (mb < nmb)
            {
                const uint8_t* rec = xsrc + ((static_cast<size_t>(mb) * EB + b) * 4 + q) * REC;
                v = __ldg(reinterpret_cast<const uint4*>(rec + lane * 16));
            }
            const int r_lo = mb * 16 + r_lane, r_hi = r_lo + 8;
            *reinterpret_cast<u32*>(dstA + r_lo * 128 + (((q * 2)     ^ (r_lo & 7)) << 4) + c_lane * 4) = v.x;
            *reinterpret_cast<u32*>(dstA + r_lo * 128 + (((q * 2 + 1) ^ (r_lo & 7)) << 4) + c_lane * 4) = v.z;
            *reinterpret_cast<u32*>(dstA + r_hi * 128 + (((q * 2)     ^ (r_hi & 7)) << 4) + c_lane * 4) = v.y;
            *reinterpret_cast<u32*>(dstA + r_hi * 128 + (((q * 2 + 1) ^ (r_hi & 7)) << 4) + c_lane * 4) = v.w;
        }
        if (warp < 4)
        {
            uint32_t sf[4];
            #pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                const int row = g * 32 + lane;
                const int mb = row >> 4, rr = row & 15;
                if (mb < nmb)
                {
                    const uint8_t* base = xsrc + (static_cast<size_t>(mb) * EB + b) * 4 * REC + 512 + rr;
                    sf[g] = uint32_t(__ldg(base + 0 * REC))
                          | (uint32_t(__ldg(base + 1 * REC)) << 8)
                          | (uint32_t(__ldg(base + 2 * REC)) << 16)
                          | (uint32_t(__ldg(base + 3 * REC)) << 24);
                }
                else sf[g] = 0x7f7f7f7fu;
            }
            thor_tc05::tmem_st_x4(warp, t_sfa_base + b * 4u, sf[0], sf[1], sf[2], sf[3]);
        }
    }
    if (warp < 4) asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");

    const uint8_t* blk_ptr[4] = {nullptr, nullptr, nullptr, nullptr};
    for (int b = 0; b < nb; ++b) blk_ptr[b] = tr3_fc2_block(A.t_fc2, A.t_ptab, pe, tr, b, bits);

    const int col0 = warp * 16 + r_lane, col1 = col0 + 8;
    const uint32_t rg = warp & 3, half_c = warp >> 2;
    const int ep_row = rg * 32 + lane;
    const int pr = warp * 4 + (lane >> 3), q_ep = lane & 7;
    const int npass = (rows + 31) / 32;

    uint32_t par[2] = {0u, 0u};
    bool pend[2] = {false, false};
    auto wait_s = [&](int s) {
        if (pend[s])
        {
            if (t == 0) thor_tc05::mbar_wait(mbar_u + s * 8u, par[s]);
            par[s] ^= 1u;
            pend[s] = false;
        }
    };

    uint4 nw0 = make_uint4(0u, 0u, 0u, 0u), nw1 = make_uint4(0u, 0u, 0u, 0u);
    u64 nw3[3] = {0, 0, 0};
    auto prefetch_w = [&](int G, int b) {
        if (bits == 4)
        {
            const uint8_t* p = blk_ptr[b] + static_cast<size_t>(G * 8 + warp) * TR4W_NT + lane * 16;
            nw0 = tr4w_ld128_p256(p);
            nw1 = tr4w_ld128_p256(p + 512);
        }
        else
        {
            const uint8_t* p = blk_ptr[b] + static_cast<size_t>(G * 8 + warp) * (256 * 3) + lane * 8;
            #pragma unroll
            for (int n = 0; n < trw_nw<3>(); ++n) nw3[n] = tr4w_ld64_ef(p + n * 256);
        }
    };

    if (nb > 0 && g0 < g_end) prefetch_w(g0, 0);

    auto decode_b = [&](int G, int b, int stg, bool has_next, int nG, int nb_n) {
        const uint4 cw0 = nw0, cw1 = nw1;
        const u64 cw3[3] = {nw3[0], nw3[1], nw3[2]};
        if (has_next) prefetch_w(nG, nb_n);

        const __half vh = A.t_v3b[(static_cast<size_t>(tr[2]) + b) * (HID / 128) + G];
        __half2 ms2, a_sc, b_sc;
        uint32_t sfb_my;
        split_scale_fast(vh, ms2, a_sc, b_sc, sfb_my);
        if (warp < 4) thor_tc05::tmem_st_x4(warp, t_sfb_base + stg * 4u, sfb_my, sfb_my, sfb_my, sfb_my);

        uint8_t* dstB = sB + stg * 16384;
        if (bits == 4)
        {
            const u32 w8[8] = {cw0.x, cw0.y, cw0.z, cw0.w, cw1.x, cw1.y, cw1.z, cw1.w};
            #pragma unroll
            for (int q = 0; q < 4; ++q)
            {
                const u32 c0 = w8[2 * q], c1 = w8[2 * q + 1];
                const u32 b0 = __shfl_sync(0xffffffffu, c0, prev_lane);
                const u32 b1 = __shfl_sync(0xffffffffu, c1, prev_lane);
                uint16_t p0[2], p1[2], q0[2], q1[2];
                decode_k4_e4_sc<CB>(c0, b0, ms2, a_sc, b_sc, p0, p1);
                decode_k4_e4_sc<CB>(c1, b1, ms2, a_sc, b_sc, q0, q1);
                *reinterpret_cast<u32*>(dstB + col0 * 128 + (((q * 2)     ^ (col0 & 7)) << 4) + c_lane * 4) = u32(p0[0]) | (u32(q0[0]) << 16);
                *reinterpret_cast<u32*>(dstB + col0 * 128 + (((q * 2 + 1) ^ (col0 & 7)) << 4) + c_lane * 4) = u32(p0[1]) | (u32(q0[1]) << 16);
                *reinterpret_cast<u32*>(dstB + col1 * 128 + (((q * 2)     ^ (col1 & 7)) << 4) + c_lane * 4) = u32(p1[0]) | (u32(q1[0]) << 16);
                *reinterpret_cast<u32*>(dstB + col1 * 128 + (((q * 2 + 1) ^ (col1 & 7)) << 4) + c_lane * 4) = u32(p1[1]) | (u32(q1[1]) << 16);
            }
        }
        else
        {
            #pragma unroll
            for (int q = 0; q < 4; ++q)
            {
                const u32 c0 = trw_chunk<3>(cw3, 2 * q), c1 = trw_chunk<3>(cw3, 2 * q + 1);
                const u32 b0 = __shfl_sync(0xffffffffu, c0, prev_lane);
                const u32 b1 = __shfl_sync(0xffffffffu, c1, prev_lane);
                uint16_t p0[2], p1[2], q0[2], q1[2];
                decode_k3_e4_sc<CB>(c0, b0, ms2, a_sc, b_sc, p0, p1);
                decode_k3_e4_sc<CB>(c1, b1, ms2, a_sc, b_sc, q0, q1);
                *reinterpret_cast<u32*>(dstB + col0 * 128 + (((q * 2)     ^ (col0 & 7)) << 4) + c_lane * 4) = u32(p0[0]) | (u32(q0[0]) << 16);
                *reinterpret_cast<u32*>(dstB + col0 * 128 + (((q * 2 + 1) ^ (col0 & 7)) << 4) + c_lane * 4) = u32(p0[1]) | (u32(q0[1]) << 16);
                *reinterpret_cast<u32*>(dstB + col1 * 128 + (((q * 2)     ^ (col1 & 7)) << 4) + c_lane * 4) = u32(p1[0]) | (u32(q1[0]) << 16);
                *reinterpret_cast<u32*>(dstB + col1 * 128 + (((q * 2 + 1) ^ (col1 & 7)) << 4) + c_lane * 4) = u32(p1[1]) | (u32(q1[1]) << 16);
            }
        }
        if (warp < 4) asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    };

    for (int G = g0; G < g_end; ++G)
    {
        if (nb > 0)
        {
            const bool has_next0 = (nb > 1) || (G + 1 < g_end);
            decode_b(G, 0, 0, has_next0, (nb > 1) ? G : (G + 1), (nb > 1) ? 1 : 0);
            __syncthreads();
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

            for (int b = 0; b < nb; ++b)
            {
                const int stg = b & 1, nstg = stg ^ 1;
                const uint32_t t_sfa = t_sfa_base + b * 4u;
                const uint32_t t_sfb = t_sfb_base + stg * 4u;
                if (warp == 0 && thor_tc05::elect_one())
                {
                    const uint32_t a0 = sa_u + b * 16384u;
                    const uint32_t b0 = sb_u + stg * 16384u;
                    const uint32_t acc = b ? 1u : 0u;
                    thor_tc05::mma_mxf8(tc, thor_tc05::desc_sw128(a0),      thor_tc05::desc_sw128(b0),      thor_tc05::idesc_mxf8(128, 128, 0, 0), t_sfa, t_sfb, acc);
                    thor_tc05::mma_mxf8(tc, thor_tc05::desc_sw128(a0 + 32), thor_tc05::desc_sw128(b0 + 32), thor_tc05::idesc_mxf8(128, 128, 1, 1), t_sfa, t_sfb, 1u);
                    thor_tc05::mma_mxf8(tc, thor_tc05::desc_sw128(a0 + 64), thor_tc05::desc_sw128(b0 + 64), thor_tc05::idesc_mxf8(128, 128, 2, 2), t_sfa, t_sfb, 1u);
                    thor_tc05::mma_mxf8(tc, thor_tc05::desc_sw128(a0 + 96), thor_tc05::desc_sw128(b0 + 96), thor_tc05::idesc_mxf8(128, 128, 3, 3), t_sfa, t_sfb, 1u);
                    thor_tc05::mma_commit(mbar_u + stg * 8u);
                }
                pend[stg] = true;
                if (b + 1 < nb)
                {
                    wait_s(nstg);
                    __syncthreads();
                    const bool has_next = (b + 2 < nb) || (G + 1 < g_end);
                    decode_b(G, b + 1, nstg, has_next, (b + 2 < nb) ? G : (G + 1), (b + 2 < nb) ? (b + 2) : 0);
                    __syncthreads();
                    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                }
            }
            wait_s(0); wait_s(1);
            __syncthreads();
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        }

        // Epilogue: stage TMEM tc -> sB (32 KB = 128 rows x 256 B) leaving sA (64 KB) 100% intact!
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub)
        {
            const uint32_t blk = half_c * 2u + sub;
            uint32_t g0v[16], g1v[16];
            if (nb > 0)
            {
                tmem_ld_x16(rg, tc + blk * 32u,       g0v);
                tmem_ld_x16(rg, tc + blk * 32u + 16u, g1v);
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            }
            else
            {
                #pragma unroll
                for (int i = 0; i < 16; ++i) { g0v[i] = 0; g1v[i] = 0; }
            }
            const int ch0 = blk * 4;
            *reinterpret_cast<uint4*>(sB + ep_row * 256 + swz16(ch0 + 0, ep_row) * 16) = pack_h8_u32(g0v);
            *reinterpret_cast<uint4*>(sB + ep_row * 256 + swz16(ch0 + 1, ep_row) * 16) = pack_h8_u32(g0v + 8);
            *reinterpret_cast<uint4*>(sB + ep_row * 256 + swz16(ch0 + 2, ep_row) * 16) = pack_h8_u32(g1v);
            *reinterpret_cast<uint4*>(sB + ep_row * 256 + swz16(ch0 + 3, ep_row) * 16) = pack_h8_u32(g1v + 8);
        }
        __syncthreads();

        const __half* sgp = A.t_sg + HID + G * 128 + q_ep * 16;
        float sv[16];
        #pragma unroll
        for (int j = 0; j < 2; ++j)
        {
            const uint4 sr = *reinterpret_cast<const uint4*>(sgp + j * 8);
            const u32 sw[4] = {sr.x, sr.y, sr.z, sr.w};
            #pragma unroll
            for (int e = 0; e < 4; ++e)
            {
                const float2 s2 = __half22float2(as_h2(sw[e]));
                sv[j * 8 + e * 2] = s2.x; sv[j * 8 + e * 2 + 1] = s2.y;
            }
        }
        #pragma unroll 1
        for (int p = 0; p < npass; ++p)
        {
            if (warp * 4 + p * 32 >= rows) break;
            const int rp = pr + p * 32;
            const bool act = rp < rows;
            float v[16];
            #pragma unroll
            for (int j = 0; j < 2; ++j)
            {
                const uint4 zr = act ? *reinterpret_cast<const uint4*>(sB + rp * 256 + swz16(q_ep * 2 + j, rp) * 16) : make_uint4(0u, 0u, 0u, 0u);
                const u32 zw[4] = {zr.x, zr.y, zr.z, zr.w};
                #pragma unroll
                for (int e = 0; e < 4; ++e)
                {
                    const float2 z2 = __half22float2(as_h2(zw[e]));
                    v[j * 8 + e * 2] = z2.x; v[j * 8 + e * 2 + 1] = z2.y;
                }
            }
            had128_l16(v, lane);
            if (act)
            {
                const float rw = A.rr_w[r0 + rp];
                __half* yp = A.yw + static_cast<size_t>(r0 + rp) * HID + G * 128 + q_ep * 16;
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                {
                    uint4 o;
                    o.x = pack_h2(rw * (v[j * 8] * sv[j * 8]), rw * (v[j * 8 + 1] * sv[j * 8 + 1]));
                    o.y = pack_h2(rw * (v[j * 8 + 2] * sv[j * 8 + 2]), rw * (v[j * 8 + 3] * sv[j * 8 + 3]));
                    o.z = pack_h2(rw * (v[j * 8 + 4] * sv[j * 8 + 4]), rw * (v[j * 8 + 5] * sv[j * 8 + 5]));
                    o.w = pack_h2(rw * (v[j * 8 + 6] * sv[j * 8 + 6]), rw * (v[j * 8 + 7] * sv[j * 8 + 7]));
                    tr4w_st128_el(yp + j * 8, o);
                }
            }
        }
        if (A.wtc)
        {
            __threadfence();
            __syncwarp();
            #pragma unroll 1
            for (int p = 0; p < npass; ++p)
            {
                if (warp * 4 + p * 32 >= rows) break;
                const int rp = pr + p * 32;
                const bool act = rp < rows;
                wt_combine_w4<2>(A, G, act ? A.rr_row[r0 + rp] : 0, act, q_ep, lane);
            }
        }
        __syncthreads();
    }
    if (warp == 0) thor_tc05::tmem_dealloc(tbase, 256);
#endif
}

inline int enabled_mask()
{
    static int v = -1;
    if (v < 0)
    {
        const char* e = std::getenv("THOR_TC05_WT");
        v = (e && e[0]) ? std::atoi(e) : 0;
        if (v == 1) v = 3;
    }
    return v;
}
inline int min_m()
{
    static int v = -1;
    if (v < 0)
    {
        const char* e = std::getenv("THOR_TC05_WT_MINM");
        v = (e && e[0]) ? std::atoi(e) : 16;
    }
    return v;
}
inline bool fc1_enabled() { return (enabled_mask() & 3) != 0; }
inline bool fc2_enabled() { return (enabled_mask() & 5) != 0; }
inline int enabled() { return enabled_mask() != 0 ? 1 : 0; }

template <int EB, int CB>
inline void launch_fc1t_tc05(const Expert& A, cudaStream_t st)
{
    static bool attr = false;
    if (!attr)
    {
        cudaFuncSetAttribute(k_pf_fc1t_tc05<EB, CB>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(FC1T_TC05_SMEM));
        cudaFuncSetAttribute(k_pf_fc1t_tc05<EB, CB>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        attr = true;
    }
    k_pf_fc1t_tc05<EB, CB><<<dim3(2 * EB, wt_tiles(A)), 256, FC1T_TC05_SMEM, st>>>(A);
}

template <int EB, int CB>
inline void launch_fc2t_tc05(const Expert& A, cudaStream_t st)
{
    static bool attr = false;
    if (!attr)
    {
        cudaFuncSetAttribute(k_pf_fc2t_tc05<EB, CB>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(FC2T_TC05_SMEM));
        cudaFuncSetAttribute(k_pf_fc2t_tc05<EB, CB>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        attr = true;
    }
    const int n_g_blks = ((HID / 128) + FC2T_G_PER_CTA - 1) / FC2T_G_PER_CTA;
    k_pf_fc2t_tc05<EB, CB><<<dim3(wt_tiles(A), n_g_blks), 256, FC2T_TC05_SMEM, st>>>(A);
}

}  // namespace thor_tc05_wt
