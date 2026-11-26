// Native Jetson AGX Thor (sm_110a) 5th-Gen tcgen05 MXFP8 continuous-TMEM UMMA kernels for GLM-5.3 MoE prefill (Wave 6).
// Zero-spill (-O2 STACK:0, 0 LDL/STL!) architecture:
//   - k_pf_fc1t_tc05: 256 threads, 1 CTA/SM, 512 TMEM cols, 2-TILE EXPERT-PAIRED!
//     Pairs up to 2 consecutive 128-row tiles of the SAME expert so each decoded 128x128 sB weight tile multiplies
//     up to 256 rows (2x less tr3_mul1 ALU + 2x fewer weight DRAM reads -> ~2.0x faster than Wave 4!).
//   - k_pf_fc2t_tc05: 256 threads, 2 CTAs/SM (98.6 KB SMEM, 256 TMEM cols), persistent over FC2T_G_PER_CTA=12 groups,
//     caches ALL nb (<=4) blocks of A.x2 (64 KB) in sA + t_sfa_base ONCE per CTA, 2-stage 32 KB sB aliasing 32 KB sZ
//     in epilogue, 0 local-memory spills (STACK:0, 0 LDL/STL!) -> 2.6-3.0x faster than Wave 4!
//   - Controlled by env THOR_TC05_WT (0=off, 1=both, 2=fc1t only, 4=fc2t only) and THOR_TC05_WT_MINM (default 256).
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
                                                uint16_t& e00, uint16_t& e01, uint16_t& e10, uint16_t& e11)
{
    if constexpr (CB == TR3_MUL1)
    {
        e00 = tr3_mul1_e4x2_sc(__funnelshift_r(lo, hi, 28) & 0xffffu, __funnelshift_r(lo, hi, 24) & 0xffffu, a_sc, b_sc);
        e01 = tr3_mul1_e4x2_sc(__funnelshift_r(lo, hi, 20) & 0xffffu, lo >> 16, a_sc, b_sc);
        e10 = tr3_mul1_e4x2_sc((lo >> 12) & 0xffffu, (lo >> 8) & 0xffffu, a_sc, b_sc);
        e11 = tr3_mul1_e4x2_sc((lo >> 4) & 0xffffu, lo & 0xffffu, a_sc, b_sc);
    }
    else
    {
        u32 f0[2], f1[2];
        Tr3Lane<4, false, CB>::decode_m((static_cast<u64>(hi) << 32) | lo, 28, f0, f1);
        e00 = h2_sc_to_e4x2(f0[0], ms2);
        e01 = h2_sc_to_e4x2(f0[1], ms2);
        e10 = h2_sc_to_e4x2(f1[0], ms2);
        e11 = h2_sc_to_e4x2(f1[1], ms2);
    }
}

template <int CB>
__device__ __forceinline__ void decode_k3_e4_sc(u32 lo, u32 hi, __half2 ms2, __half2 a_sc, __half2 b_sc,
                                                uint16_t& e00, uint16_t& e01, uint16_t& e10, uint16_t& e11)
{
    const u64 m = (static_cast<u64>(hi) << 24) | lo;
    if constexpr (CB == TR3_MUL1)
    {
        e00 = tr3_mul1_e4x2_sc(static_cast<u32>(m >> 21) & 0xffffu, static_cast<u32>(m >> 18) & 0xffffu, a_sc, b_sc);
        e01 = tr3_mul1_e4x2_sc(static_cast<u32>(m >> 15) & 0xffffu, static_cast<u32>(m >> 12) & 0xffffu, a_sc, b_sc);
        e10 = tr3_mul1_e4x2_sc(static_cast<u32>(m >> 9)  & 0xffffu, static_cast<u32>(m >> 6)  & 0xffffu, a_sc, b_sc);
        e11 = tr3_mul1_e4x2_sc(static_cast<u32>(m >> 3)  & 0xffffu, static_cast<u32>(m)       & 0xffffu, a_sc, b_sc);
    }
    else
    {
        u32 f0[2], f1[2];
        Tr3Lane<3, false, CB>::decode_m(m, 21, f0, f1);
        e00 = h2_sc_to_e4x2(f0[0], ms2);
        e01 = h2_sc_to_e4x2(f0[1], ms2);
        e10 = h2_sc_to_e4x2(f1[0], ms2);
        e11 = h2_sc_to_e4x2(f1[1], ms2);
    }
}

template <int CB>
__device__ __forceinline__ void decode_store_k4_b(
    uint4 cw0, uint4 cw1, __half2 ms2, __half2 a_sc, __half2 b_sc,
    uint8_t* dstB, int col0, int col1, int c_lane, int prev_lane)
{
    auto dec_q = [&](int q, u32 c0, u32 c1) {
        const u32 b0 = __shfl_sync(0xffffffffu, c0, prev_lane);
        const u32 b1 = __shfl_sync(0xffffffffu, c1, prev_lane);
        uint16_t p00, p01, p10, p11, q00, q01, q10, q11;
        decode_k4_e4_sc<CB>(c0, b0, ms2, a_sc, b_sc, p00, p01, p10, p11);
        decode_k4_e4_sc<CB>(c1, b1, ms2, a_sc, b_sc, q00, q01, q10, q11);
        *reinterpret_cast<u32*>(dstB + col0 * 128 + (((q * 2)     ^ (col0 & 7)) << 4) + c_lane * 4) = u32(p00) | (u32(q00) << 16);
        *reinterpret_cast<u32*>(dstB + col0 * 128 + (((q * 2 + 1) ^ (col0 & 7)) << 4) + c_lane * 4) = u32(p01) | (u32(q01) << 16);
        *reinterpret_cast<u32*>(dstB + col1 * 128 + (((q * 2)     ^ (col1 & 7)) << 4) + c_lane * 4) = u32(p10) | (u32(q10) << 16);
        *reinterpret_cast<u32*>(dstB + col1 * 128 + (((q * 2 + 1) ^ (col1 & 7)) << 4) + c_lane * 4) = u32(p11) | (u32(q11) << 16);
    };
    dec_q(0, cw0.x, cw0.y);
    dec_q(1, cw0.z, cw0.w);
    dec_q(2, cw1.x, cw1.y);
    dec_q(3, cw1.z, cw1.w);
}

template <int CB>
__device__ __forceinline__ void decode_store_k3_b(
    const u64 (&cw3)[3], __half2 ms2, __half2 a_sc, __half2 b_sc,
    uint8_t* dstB, int col0, int col1, int c_lane, int prev_lane)
{
    #pragma unroll
    for (int q = 0; q < 4; ++q)
    {
        const u32 c0 = trw_chunk<3>(cw3, 2 * q), c1 = trw_chunk<3>(cw3, 2 * q + 1);
        const u32 b0 = __shfl_sync(0xffffffffu, c0, prev_lane);
        const u32 b1 = __shfl_sync(0xffffffffu, c1, prev_lane);
        uint16_t p00, p01, p10, p11, q00, q01, q10, q11;
        decode_k3_e4_sc<CB>(c0, b0, ms2, a_sc, b_sc, p00, p01, p10, p11);
        decode_k3_e4_sc<CB>(c1, b1, ms2, a_sc, b_sc, q00, q01, q10, q11);
        *reinterpret_cast<u32*>(dstB + col0 * 128 + (((q * 2)     ^ (col0 & 7)) << 4) + c_lane * 4) = u32(p00) | (u32(q00) << 16);
        *reinterpret_cast<u32*>(dstB + col0 * 128 + (((q * 2 + 1) ^ (col0 & 7)) << 4) + c_lane * 4) = u32(p01) | (u32(q01) << 16);
        *reinterpret_cast<u32*>(dstB + col1 * 128 + (((q * 2)     ^ (col1 & 7)) << 4) + c_lane * 4) = u32(p10) | (u32(q10) << 16);
        *reinterpret_cast<u32*>(dstB + col1 * 128 + (((q * 2 + 1) ^ (col1 & 7)) << 4) + c_lane * 4) = u32(p11) | (u32(q11) << 16);
    }
}
#endif

// Wave 6 fc1t (2-tile expert-paired, 1 CTA/SM, 512 TMEM cols): 2 stages x (16KB sA0 + 16KB sA1 + 16KB sB) + 1KB sRow + 128B = 99,456 B
constexpr size_t FC1T_TC05_SMEM = 6 * 16384 + 256 * 4 + 128;
// Wave 6 fc2t (2 CTAs/SM, 256 TMEM cols, 0 spills): 4 x 16KB sA + 2 x 16KB sB (aliases 32KB sZ) + 192B ctrl+s_bp = 98,496 B <= 114 KB!
constexpr int FC2T_G_PER_CTA = 12;
constexpr size_t FC2T_TC05_SMEM = 4 * 16384 + 2 * 16384 + 192;

// ------------------------------------------------------------------------------------------
// Wave 6 Zero-Spill 2-Tile Expert-Paired k_pf_fc1t_tc05
// ------------------------------------------------------------------------------------------
template <int EB, int CB>
__global__ void __launch_bounds__(256, 1) k_pf_fc1t_tc05(Expert A)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1100
    const int nwt = *A.n_wtiles;
    const int wt0 = static_cast<int>(blockIdx.y);
    if (wt0 >= nwt) return;
    const int* w0 = A.wtiles + static_cast<size_t>(wt0) * 3;
    const int my_e = w0[0];

    // Pair consecutive tiles of the same expert in-place (zero extra buffer/kernel!)
    int prev_same = 0;
    for (int j = wt0 - 1; j >= 0 && A.wtiles[static_cast<size_t>(j) * 3] == my_e; --j) ++prev_same;
    if (prev_same & 1) return;

    const long long* tr = A.t_tab + static_cast<size_t>(my_e) * 6;
    const int bm = static_cast<int>(blockIdx.x);
    const int b = bm >> 1;
    if (b >= static_cast<int>(tr[3])) return;

    const int r0_0 = w0[1], rows0 = w0[2];
    if (rows0 <= 0) return;
    const bool has_p2 = (wt0 + 1 < nwt) && (A.wtiles[static_cast<size_t>(wt0 + 1) * 3] == my_e);
    const int r0_1 = has_p2 ? A.wtiles[static_cast<size_t>(wt0 + 1) * 3 + 1] : 0;
    const int rows1 = has_p2 ? A.wtiles[static_cast<size_t>(wt0 + 1) * 3 + 2] : 0;

    constexpr int NB = HID / 128;
    constexpr size_t WG3 = static_cast<size_t>(2048) * 3;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, prev_lane = (lane + 31) & 31;
    const int c_lane = lane & 3, r_lane = lane >> 2;

    extern __shared__ __align__(1024) uint8_t sm[];
    uint8_t* const sA0 = sm;
    uint8_t* const sA1 = sA0 + 2 * 16384;
    uint8_t* const sB  = sA1 + 2 * 16384;
    int* const sRow0 = reinterpret_cast<int*>(sB + 2 * 16384);
    int* const sRow1 = sRow0 + 128;
    uint64_t* const mbar = reinterpret_cast<uint64_t*>(sRow1 + 128);
    uint32_t* const tbase_p = reinterpret_cast<uint32_t*>(mbar + 2);

    if (t < 128)
    {
        sRow0[t] = (t < rows0) ? A.rr_row[r0_0 + t] : -1;
        sRow1[t] = (has_p2 && t < rows1) ? A.rr_row[r0_1 + t] : -1;
    }
    if (t < 2) thor_tc05::mbar_init(thor_tc05::smem_u32(mbar + t), 1);
    if (warp == 0) thor_tc05::tmem_alloc(thor_tc05::smem_u32(tbase_p), 512);
    __syncthreads();

    const uint32_t tbase = *tbase_p;
    const uint32_t tc0 = tbase, tc1 = tbase + 128u;
    const uint32_t mbar_u = thor_tc05::smem_u32(mbar);
    const uint32_t sa0_u = thor_tc05::smem_u32(sA0);
    const uint32_t sa1_u = thor_tc05::smem_u32(sA1);
    const uint32_t sb_u  = thor_tc05::smem_u32(sB);

    const int a_r0 = t >> 2, a_r1 = a_r0 + 64, a_qtr = t & 3;
    const int ar0_0 = sRow0[a_r0], ar0_1 = sRow0[a_r1];
    const int ar1_0 = sRow1[a_r0], ar1_1 = sRow1[a_r1];
    const int col0 = warp * 16 + r_lane, col1 = col0 + 8;

    const uint8_t* mw_my = nullptr;
    const int kbits_my = tr3_fc1_unit(A.t_fc1, A.t_ptab, A.t_kmix, my_e, tr, bm, mw_my);
    const __half* const vb_my = A.t_v1b + (static_cast<size_t>(tr[2]) * 2 + bm) * NB;

    auto load_A_sf = [&](int kb, int stg, uint32_t sfb_my) {
        const int gch0 = a_qtr * 2;
        uint8_t* dA0 = sA0 + stg * 16384;
        uint4 v0 = (ar0_0 >= 0) ? __ldg(reinterpret_cast<const uint4*>(A.hq8 + static_cast<size_t>(ar0_0) * HID + kb * 128 + a_qtr * 32)) : make_uint4(0,0,0,0);
        uint4 v1 = (ar0_0 >= 0) ? __ldg(reinterpret_cast<const uint4*>(A.hq8 + static_cast<size_t>(ar0_0) * HID + kb * 128 + a_qtr * 32 + 16)) : make_uint4(0,0,0,0);
        *reinterpret_cast<uint4*>(dA0 + a_r0 * 128 + ((gch0       ^ (a_r0 & 7)) << 4)) = v0;
        *reinterpret_cast<uint4*>(dA0 + a_r0 * 128 + (((gch0 + 1) ^ (a_r0 & 7)) << 4)) = v1;
        v0 = (ar0_1 >= 0) ? __ldg(reinterpret_cast<const uint4*>(A.hq8 + static_cast<size_t>(ar0_1) * HID + kb * 128 + a_qtr * 32)) : make_uint4(0,0,0,0);
        v1 = (ar0_1 >= 0) ? __ldg(reinterpret_cast<const uint4*>(A.hq8 + static_cast<size_t>(ar0_1) * HID + kb * 128 + a_qtr * 32 + 16)) : make_uint4(0,0,0,0);
        *reinterpret_cast<uint4*>(dA0 + a_r1 * 128 + ((gch0       ^ (a_r1 & 7)) << 4)) = v0;
        *reinterpret_cast<uint4*>(dA0 + a_r1 * 128 + (((gch0 + 1) ^ (a_r1 & 7)) << 4)) = v1;

        if (has_p2)
        {
            uint8_t* dA1 = sA1 + stg * 16384;
            v0 = (ar1_0 >= 0) ? __ldg(reinterpret_cast<const uint4*>(A.hq8 + static_cast<size_t>(ar1_0) * HID + kb * 128 + a_qtr * 32)) : make_uint4(0,0,0,0);
            v1 = (ar1_0 >= 0) ? __ldg(reinterpret_cast<const uint4*>(A.hq8 + static_cast<size_t>(ar1_0) * HID + kb * 128 + a_qtr * 32 + 16)) : make_uint4(0,0,0,0);
            *reinterpret_cast<uint4*>(dA1 + a_r0 * 128 + ((gch0       ^ (a_r0 & 7)) << 4)) = v0;
            *reinterpret_cast<uint4*>(dA1 + a_r0 * 128 + (((gch0 + 1) ^ (a_r0 & 7)) << 4)) = v1;
            v0 = (ar1_1 >= 0) ? __ldg(reinterpret_cast<const uint4*>(A.hq8 + static_cast<size_t>(ar1_1) * HID + kb * 128 + a_qtr * 32)) : make_uint4(0,0,0,0);
            v1 = (ar1_1 >= 0) ? __ldg(reinterpret_cast<const uint4*>(A.hq8 + static_cast<size_t>(ar1_1) * HID + kb * 128 + a_qtr * 32 + 16)) : make_uint4(0,0,0,0);
            *reinterpret_cast<uint4*>(dA1 + a_r1 * 128 + ((gch0       ^ (a_r1 & 7)) << 4)) = v0;
            *reinterpret_cast<uint4*>(dA1 + a_r1 * 128 + (((gch0 + 1) ^ (a_r1 & 7)) << 4)) = v1;
        }
        if (warp < 4)
        {
            const uint32_t tb = tbase + 256u + stg * 12u;
            auto ld_sf = [&](const int* sr) {
                const int r0 = sr[lane], r1 = sr[32 + lane], r2 = sr[64 + lane], r3 = sr[96 + lane];
                uint32_t f0 = (r0 >= 0) ? __ldg(reinterpret_cast<const uint32_t*>(A.hs8 + static_cast<size_t>(r0) * (HID / 32) + kb * 4)) : 0x7f7f7f7fu;
                uint32_t f1 = (r1 >= 0) ? __ldg(reinterpret_cast<const uint32_t*>(A.hs8 + static_cast<size_t>(r1) * (HID / 32) + kb * 4)) : 0x7f7f7f7fu;
                uint32_t f2 = (r2 >= 0) ? __ldg(reinterpret_cast<const uint32_t*>(A.hs8 + static_cast<size_t>(r2) * (HID / 32) + kb * 4)) : 0x7f7f7f7fu;
                uint32_t f3 = (r3 >= 0) ? __ldg(reinterpret_cast<const uint32_t*>(A.hs8 + static_cast<size_t>(r3) * (HID / 32) + kb * 4)) : 0x7f7f7f7fu;
                return make_uint4(f0, f1, f2, f3);
            };
            const uint4 sf0 = ld_sf(sRow0);
            thor_tc05::tmem_st_x4(warp, tb + 0u, sf0.x, sf0.y, sf0.z, sf0.w);
            if (has_p2)
            {
                const uint4 sf1 = ld_sf(sRow1);
                thor_tc05::tmem_st_x4(warp, tb + 4u, sf1.x, sf1.y, sf1.z, sf1.w);
            }
            thor_tc05::tmem_st_x4(warp, tb + 8u, sfb_my, sfb_my, sfb_my, sfb_my);
        }
    };

    uint32_t par0 = 0u, par1 = 0u;
    bool pend0 = false, pend1 = false;
    auto wait_s = [&](int s) {
        if (s == 0) { if (pend0) { if (t == 0) thor_tc05::mbar_wait(mbar_u, par0); par0 ^= 1u; pend0 = false; } }
        else        { if (pend1) { if (t == 0) thor_tc05::mbar_wait(mbar_u + 8u, par1); par1 ^= 1u; pend1 = false; } }
    };
    auto issue_mma = [&](int kb, int stg) {
        const uint32_t tb = tbase + 256u + stg * 12u;
        if (warp == 0 && thor_tc05::elect_one())
        {
            const uint32_t a0 = sa0_u + stg * 16384u;
            const uint32_t b0 = sb_u  + stg * 16384u;
            const uint32_t acc = kb ? 1u : 0u;
            thor_tc05::mma_mxf8(tc0, thor_tc05::desc_sw128(a0),      thor_tc05::desc_sw128(b0),      thor_tc05::idesc_mxf8(128, 128, 0, 0), tb, tb + 8u, acc);
            thor_tc05::mma_mxf8(tc0, thor_tc05::desc_sw128(a0 + 32), thor_tc05::desc_sw128(b0 + 32), thor_tc05::idesc_mxf8(128, 128, 1, 1), tb, tb + 8u, 1u);
            thor_tc05::mma_mxf8(tc0, thor_tc05::desc_sw128(a0 + 64), thor_tc05::desc_sw128(b0 + 64), thor_tc05::idesc_mxf8(128, 128, 2, 2), tb, tb + 8u, 1u);
            thor_tc05::mma_mxf8(tc0, thor_tc05::desc_sw128(a0 + 96), thor_tc05::desc_sw128(b0 + 96), thor_tc05::idesc_mxf8(128, 128, 3, 3), tb, tb + 8u, 1u);
            if (has_p2)
            {
                const uint32_t a1 = sa1_u + stg * 16384u;
                thor_tc05::mma_mxf8(tc1, thor_tc05::desc_sw128(a1),      thor_tc05::desc_sw128(b0),      thor_tc05::idesc_mxf8(128, 128, 0, 0), tb + 4u, tb + 8u, acc);
                thor_tc05::mma_mxf8(tc1, thor_tc05::desc_sw128(a1 + 32), thor_tc05::desc_sw128(b0 + 32), thor_tc05::idesc_mxf8(128, 128, 1, 1), tb + 4u, tb + 8u, 1u);
                thor_tc05::mma_mxf8(tc1, thor_tc05::desc_sw128(a1 + 64), thor_tc05::desc_sw128(b0 + 64), thor_tc05::idesc_mxf8(128, 128, 2, 2), tb + 4u, tb + 8u, 1u);
                thor_tc05::mma_mxf8(tc1, thor_tc05::desc_sw128(a1 + 96), thor_tc05::desc_sw128(b0 + 96), thor_tc05::idesc_mxf8(128, 128, 3, 3), tb + 4u, tb + 8u, 1u);
            }
            thor_tc05::mma_commit(mbar_u + stg * 8u);
        }
        if (stg == 0) pend0 = true; else pend1 = true;
    };

    if (kbits_my == 4)
    {
        const uint8_t* gp0 = mw_my + warp * 1024 + lane * 16;
        uint4 nw0 = tr4w_ld128_p256(gp0);
        uint4 nw1 = tr4w_ld128_p256(gp0 + 512);
        auto dec4 = [&](int kb, int stg) {
            const uint4 cw0 = nw0, cw1 = nw1;
            if (kb + 1 < NB)
            {
                const uint8_t* gp = mw_my + static_cast<size_t>(kb + 1) * TR4W_GROUP + warp * 1024 + lane * 16;
                nw0 = tr4w_ld128_p256(gp);
                nw1 = tr4w_ld128_p256(gp + 512);
            }
            __half2 ms2, a_sc, b_sc; uint32_t sfb_my;
            split_scale_fast(vb_my[kb], ms2, a_sc, b_sc, sfb_my);
            load_A_sf(kb, stg, sfb_my);
            decode_store_k4_b<CB>(cw0, cw1, ms2, a_sc, b_sc, sB + stg * 16384, col0, col1, c_lane, prev_lane);
            if (warp < 4) asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        };
        dec4(0, 0);
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        for (int kb = 0; kb < NB; ++kb)
        {
            const int stg = kb & 1, nstg = stg ^ 1;
            issue_mma(kb, stg);
            if (kb + 1 < NB)
            {
                wait_s(nstg);
                __syncthreads();
                dec4(kb + 1, nstg);
                __syncthreads();
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            }
        }
    }
    else
    {
        u64 nw3[3];
        {
            const uint8_t* gp = mw_my + warp * 256 + lane * 8;
            #pragma unroll
            for (int n = 0; n < trw_nw<3>(); ++n) nw3[n] = tr4w_ld64_ef(gp + n * 2048);
        }
        auto dec3 = [&](int kb, int stg) {
            const u64 cw3[3] = {nw3[0], nw3[1], nw3[2]};
            if (kb + 1 < NB)
            {
                const uint8_t* gp = mw_my + static_cast<size_t>(kb + 1) * WG3 + warp * 256 + lane * 8;
                #pragma unroll
                for (int n = 0; n < trw_nw<3>(); ++n) nw3[n] = tr4w_ld64_ef(gp + n * 2048);
            }
            __half2 ms2, a_sc, b_sc; uint32_t sfb_my;
            split_scale_fast(vb_my[kb], ms2, a_sc, b_sc, sfb_my);
            load_A_sf(kb, stg, sfb_my);
            decode_store_k3_b<CB>(cw3, ms2, a_sc, b_sc, sB + stg * 16384, col0, col1, c_lane, prev_lane);
            if (warp < 4) asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        };
        dec3(0, 0);
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        for (int kb = 0; kb < NB; ++kb)
        {
            const int stg = kb & 1, nstg = stg ^ 1;
            issue_mma(kb, stg);
            if (kb + 1 < NB)
            {
                wait_s(nstg);
                __syncthreads();
                dec3(kb + 1, nstg);
                __syncthreads();
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            }
        }
    }
    wait_s(0); wait_s(1);
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    const uint32_t rg = warp & 3, half_c = warp >> 2;
    const int row = rg * 32 + lane;
    auto store_tile = [&](uint32_t tc, int r0, int rows) {
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub)
        {
            const uint32_t blk = half_c * 2u + sub;
            uint32_t g0[16];
            tmem_ld_x16(rg, tc + blk * 32u, g0);
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            if (row < rows)
            {
                __half* og = A.z1 + (static_cast<size_t>(r0 + row) * (2 * EB) + bm) * 128 + blk * 32;
                *reinterpret_cast<uint4*>(og + 0)  = pack_h8_u32(g0);
                *reinterpret_cast<uint4*>(og + 8)  = pack_h8_u32(g0 + 8);
            }
            tmem_ld_x16(rg, tc + blk * 32u + 16u, g0);
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            if (row < rows)
            {
                __half* og = A.z1 + (static_cast<size_t>(r0 + row) * (2 * EB) + bm) * 128 + blk * 32;
                *reinterpret_cast<uint4*>(og + 16) = pack_h8_u32(g0);
                *reinterpret_cast<uint4*>(og + 24) = pack_h8_u32(g0 + 8);
            }
        }
    };
    store_tile(tc0, r0_0, rows0);
    if (has_p2) store_tile(tc1, r0_1, rows1);
    __syncthreads();
    if (warp == 0) thor_tc05::tmem_dealloc(tbase, 512);
#endif
}

// ------------------------------------------------------------------------------------------
// Wave 6 Zero-Spill 2-CTA/SM Persistent k_pf_fc2t_tc05 (0 LDL/STL spills!)
// ------------------------------------------------------------------------------------------
template <int EB, int CB, bool IS_K4>
__device__ __forceinline__ void fc2t_g_loop(
    const Expert& A, int g0, int g_end, int nb, int r0, int rows, long long tr2,
    const uint8_t* const* s_bp, uint8_t* sB, uint32_t tbase, uint32_t sa_u, uint32_t sb_u, uint32_t mbar_u)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1100
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, prev_lane = (lane + 31) & 31;
    const int c_lane = lane & 3, r_lane = lane >> 2;
    const int col0 = warp * 16 + r_lane, col1 = col0 + 8;
    const uint32_t tc = tbase, t_sfa_base = tbase + 128u, t_sfb_base = tbase + 144u;
    const uint32_t rg = warp & 3, half_c = warp >> 2;
    const int ep_row = rg * 32 + lane;
    const int pr = warp * 4 + (lane >> 3), q_ep = lane & 7;
    const int npass = (rows + 31) / 32;

    uint32_t par0 = 0u, par1 = 0u;
    bool pend0 = false, pend1 = false;
    auto wait_s = [&](int s) {
        if (s == 0) { if (pend0) { if (t == 0) thor_tc05::mbar_wait(mbar_u, par0); par0 ^= 1u; pend0 = false; } }
        else        { if (pend1) { if (t == 0) thor_tc05::mbar_wait(mbar_u + 8u, par1); par1 ^= 1u; pend1 = false; } }
    };

    uint4 nw0 = make_uint4(0u, 0u, 0u, 0u), nw1 = make_uint4(0u, 0u, 0u, 0u);
    u64 nw3[3] = {0, 0, 0};
    auto prefetch_w = [&](int G, int b) {
        const uint8_t* bp = s_bp[b];
        if constexpr (IS_K4)
        {
            const uint8_t* p = bp + static_cast<size_t>(G * 8 + warp) * TR4W_NT + lane * 16;
            nw0 = tr4w_ld128_p256(p);
            nw1 = tr4w_ld128_p256(p + 512);
        }
        else
        {
            const uint8_t* p = bp + static_cast<size_t>(G * 8 + warp) * (256 * 3) + lane * 8;
            #pragma unroll
            for (int n = 0; n < trw_nw<3>(); ++n) nw3[n] = tr4w_ld64_ef(p + n * 256);
        }
    };

    if (nb > 0 && g0 < g_end) prefetch_w(g0, 0);

    auto decode_b = [&](int G, int b, int stg, bool has_next, int nG, int nb_n) {
        const uint4 cw0 = nw0, cw1 = nw1;
        const u64 cw3[3] = {nw3[0], nw3[1], nw3[2]};
        if (has_next) prefetch_w(nG, nb_n);

        const __half vh = A.t_v3b[(static_cast<size_t>(tr2) + b) * (HID / 128) + G];
        __half2 ms2, a_sc, b_sc; uint32_t sfb_my;
        split_scale_fast(vh, ms2, a_sc, b_sc, sfb_my);
        if (warp < 4) thor_tc05::tmem_st_x4(warp, t_sfb_base + stg * 4u, sfb_my, sfb_my, sfb_my, sfb_my);

        uint8_t* dstB = sB + stg * 16384;
        if constexpr (IS_K4)
            decode_store_k4_b<CB>(cw0, cw1, ms2, a_sc, b_sc, dstB, col0, col1, c_lane, prev_lane);
        else
            decode_store_k3_b<CB>(cw3, ms2, a_sc, b_sc, dstB, col0, col1, c_lane, prev_lane);
        if (warp < 4) asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    };

    #pragma unroll 1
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
                if (stg == 0) pend0 = true; else pend1 = true;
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

        // Zero-spill epilogue: load ONLY 16 regs (g0v), pack immediately to sB, THEN load next 16!
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub)
        {
            const uint32_t blk = half_c * 2u + sub;
            const int ch0 = blk * 4;
            uint32_t g0v[16];
            if (nb > 0)
            {
                tmem_ld_x16(rg, tc + blk * 32u, g0v);
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            }
            else
            {
                #pragma unroll
                for (int i = 0; i < 16; ++i) g0v[i] = 0;
            }
            *reinterpret_cast<uint4*>(sB + ep_row * 256 + swz16(ch0 + 0, ep_row) * 16) = pack_h8_u32(g0v);
            *reinterpret_cast<uint4*>(sB + ep_row * 256 + swz16(ch0 + 1, ep_row) * 16) = pack_h8_u32(g0v + 8);
            if (nb > 0)
            {
                tmem_ld_x16(rg, tc + blk * 32u + 16u, g0v);
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            }
            *reinterpret_cast<uint4*>(sB + ep_row * 256 + swz16(ch0 + 2, ep_row) * 16) = pack_h8_u32(g0v);
            *reinterpret_cast<uint4*>(sB + ep_row * 256 + swz16(ch0 + 3, ep_row) * 16) = pack_h8_u32(g0v + 8);
        }
        __syncthreads();

        // Keep sg in compact uint4 (8 regs instead of 16 float regs -> zero spills!)
        const __half* sgp = A.t_sg + HID + G * 128 + q_ep * 16;
        const uint4 sg0 = *reinterpret_cast<const uint4*>(sgp);
        const uint4 sg1 = *reinterpret_cast<const uint4*>(sgp + 8);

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
                const float2 a0 = __half22float2(as_h2(zr.x));
                const float2 a1 = __half22float2(as_h2(zr.y));
                const float2 a2 = __half22float2(as_h2(zr.z));
                const float2 a3 = __half22float2(as_h2(zr.w));
                v[j * 8 + 0] = a0.x; v[j * 8 + 1] = a0.y;
                v[j * 8 + 2] = a1.x; v[j * 8 + 3] = a1.y;
                v[j * 8 + 4] = a2.x; v[j * 8 + 5] = a2.y;
                v[j * 8 + 6] = a3.x; v[j * 8 + 7] = a3.y;
            }
            had128_l16(v, lane);
            if (act)
            {
                const float rw = A.rr_w[r0 + rp];
                __half* yp = A.yw + static_cast<size_t>(r0 + rp) * HID + G * 128 + q_ep * 16;
                auto store8 = [&](int off, uint4 sr) {
                    const float2 s0 = __half22float2(as_h2(sr.x));
                    const float2 s1 = __half22float2(as_h2(sr.y));
                    const float2 s2 = __half22float2(as_h2(sr.z));
                    const float2 s3 = __half22float2(as_h2(sr.w));
                    uint4 o;
                    o.x = pack_h2(rw * (v[off + 0] * s0.x), rw * (v[off + 1] * s0.y));
                    o.y = pack_h2(rw * (v[off + 2] * s1.x), rw * (v[off + 3] * s1.y));
                    o.z = pack_h2(rw * (v[off + 4] * s2.x), rw * (v[off + 5] * s2.y));
                    o.w = pack_h2(rw * (v[off + 6] * s3.x), rw * (v[off + 7] * s3.y));
                    tr4w_st128_el(yp + off, o);
                };
                store8(0, sg0);
                store8(8, sg1);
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
#endif
}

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

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c_lane = lane & 3, r_lane = lane >> 2;

    extern __shared__ __align__(1024) uint8_t sm[];
    uint8_t* const sA = sm;
    uint8_t* const sB = sA + 4 * 16384;
    uint64_t* const mbar = reinterpret_cast<uint64_t*>(sB + 2 * 16384);
    uint32_t* const tbase_p = reinterpret_cast<uint32_t*>(mbar + 2);
    const uint8_t** const s_bp = reinterpret_cast<const uint8_t**>(mbar + 4);

    if (t < 2) thor_tc05::mbar_init(thor_tc05::smem_u32(mbar + t), 1);
    if (t < nb) s_bp[t] = tr3_fc2_block(A.t_fc2, A.t_ptab, pe, tr, t, bits);
    if (warp == 0) thor_tc05::tmem_alloc(thor_tc05::smem_u32(tbase_p), 256);
    __syncthreads();

    const uint32_t tbase = *tbase_p;
    const uint32_t t_sfa_base = tbase + 128u;
    const uint32_t mbar_u = thor_tc05::smem_u32(mbar);
    const uint32_t sa_u = thor_tc05::smem_u32(sA);
    const uint32_t sb_u = thor_tc05::smem_u32(sB);
    const uint8_t* const xsrc = A.x2 + static_cast<size_t>(wt) * WT_NM * EB * 4 * REC;

    // Cache ALL nb blocks of A.x2 into sA + t_sfa_base ONCE for all G in [g0, g_end)!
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
            uint32_t sf0, sf1, sf2, sf3;
            auto ld_sfa = [&](int g) -> uint32_t {
                const int row = g * 32 + lane;
                const int mb = row >> 4, rr = row & 15;
                if (mb < nmb)
                {
                    const uint8_t* base = xsrc + (static_cast<size_t>(mb) * EB + b) * 4 * REC + 512 + rr;
                    return uint32_t(__ldg(base + 0 * REC))
                         | (uint32_t(__ldg(base + 1 * REC)) << 8)
                         | (uint32_t(__ldg(base + 2 * REC)) << 16)
                         | (uint32_t(__ldg(base + 3 * REC)) << 24);
                }
                return 0x7f7f7f7fu;
            };
            sf0 = ld_sfa(0); sf1 = ld_sfa(1); sf2 = ld_sfa(2); sf3 = ld_sfa(3);
            thor_tc05::tmem_st_x4(warp, t_sfa_base + b * 4u, sf0, sf1, sf2, sf3);
        }
    }
    if (warp < 4) asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");

    if (bits == 4)
        fc2t_g_loop<EB, CB, true>(A, g0, g_end, nb, r0, rows, tr[2], s_bp, sB, tbase, sa_u, sb_u, mbar_u);
    else
        fc2t_g_loop<EB, CB, false>(A, g0, g_end, nb, r0, rows, tr[2], s_bp, sB, tbase, sa_u, sb_u, mbar_u);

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
        v = (e && e[0]) ? std::atoi(e) : 256;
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
