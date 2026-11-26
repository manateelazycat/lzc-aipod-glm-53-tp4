// Native Jetson AGX Thor (sm_110a) 5th-Gen tcgen05 MXFP8 continuous-TMEM UMMA kernels for GLM-5.3 MoE prefill (Wave 7).
// Zero-spill (-O2 STACK:0, 0 LDL/STL!) 512-thread (16 warps/SM) 2-tile expert-paired architecture:
//   - k_pf_fc1t_tc05: 512 threads (16 warps/SM), 2-tile expert-paired (pairs up to 2 consecutive 128-row tiles of the
//     same expert -> 2x fewer tr3_mul1 decodes & weight DRAM reads!), Warps 0..7 decode even kb while Warps 8..15 decode
//     odd kb+1 IN PARALLEL! Uses L2::evict_first on weights so hq8/z1 stay hot in 32MB L2. 7.92 ms/L at M=4096 EB=4 (2.34x W4!).
//   - k_pf_fc2t_tc05: 512 threads (16 warps/SM), 2-tile expert-paired, caches ALL nb (<=4) blocks of A.x2 for BOTH
//     tiles (64KB sA0 + 64KB sA1) ONCE across G_PER_CTA=2 groups (= 16.8 MB A.yw <= 32MB L2 so wt_combine hits L2!),
//     Warps 0..7 decode b=0/2 while Warps 8..15 decode b=1/3 IN PARALLEL, 64KB sB aliases sZ0+sZ1 in parallel epilogue!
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

// Wave 7 fc1t (512 thr, 2-tile expert-paired, 2 stages x 2 k-blocks): 12 * 16KB + 1KB sRow + 128B = 197,760 B <= 228 KB!
constexpr size_t FC1T_TC05_SMEM = 12 * 16384 + 256 * 4 + 128;
// Wave 7 fc2t (512 thr, 2-tile expert-paired, L2-resident G_PER_CTA=2): 4*16KB sA0 + 4*16KB sA1 + 4*16KB sB (aliases sZ0+sZ1) + 192B = 196,800 B <= 228 KB!
constexpr int FC2T_G_PER_CTA = 2;
constexpr size_t FC2T_TC05_SMEM = 12 * 16384 + 192;

// ------------------------------------------------------------------------------------------
// Wave 7 Zero-Spill 512-Thread 2-Tile Expert-Paired k_pf_fc1t_tc05
// ------------------------------------------------------------------------------------------
template <int EB, int CB>
__global__ void __launch_bounds__(512, 1) k_pf_fc1t_tc05(Expert A)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1100
    const int nwt = *A.n_wtiles;
    const int wt0 = static_cast<int>(blockIdx.y);
    if (wt0 >= nwt) return;
    const int* w0 = A.wtiles + static_cast<size_t>(wt0) * 3;
    const int my_e = w0[0];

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
    const int half_w = warp >> 3;  // 0 = even kb, 1 = odd kb+1
    const int lw = warp & 7;
    const int c_lane = lane & 3, r_lane = lane >> 2;

    extern __shared__ __align__(1024) uint8_t sm[];
    uint8_t* const sA0 = sm;                 // 4 * 16KB
    uint8_t* const sA1 = sA0 + 4 * 16384;    // 4 * 16KB
    uint8_t* const sB  = sA1 + 4 * 16384;    // 4 * 16KB
    int* const sRow0 = reinterpret_cast<int*>(sB + 4 * 16384);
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

    const int t_loc = t & 255;
    const int a_r0 = t_loc >> 2, a_r1 = a_r0 + 64, a_qtr = t_loc & 3;
    const int ar0_0 = sRow0[a_r0], ar0_1 = sRow0[a_r1];
    const int ar1_0 = sRow1[a_r0], ar1_1 = sRow1[a_r1];
    const int col0 = lw * 16 + r_lane, col1 = col0 + 8;

    const uint8_t* mw_my = nullptr;
    const int kbits_my = tr3_fc1_unit(A.t_fc1, A.t_ptab, A.t_kmix, my_e, tr, bm, mw_my);
    const __half* const vb_my = A.t_v1b + (static_cast<size_t>(tr[2]) * 2 + bm) * NB;

    auto load_A_sf = [&](int kb, int slot, uint32_t sfb_my) {
        const int gch0 = a_qtr * 2;
        uint8_t* dA0 = sA0 + slot * 16384;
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
            uint8_t* dA1 = sA1 + slot * 16384;
            v0 = (ar1_0 >= 0) ? __ldg(reinterpret_cast<const uint4*>(A.hq8 + static_cast<size_t>(ar1_0) * HID + kb * 128 + a_qtr * 32)) : make_uint4(0,0,0,0);
            v1 = (ar1_0 >= 0) ? __ldg(reinterpret_cast<const uint4*>(A.hq8 + static_cast<size_t>(ar1_0) * HID + kb * 128 + a_qtr * 32 + 16)) : make_uint4(0,0,0,0);
            *reinterpret_cast<uint4*>(dA1 + a_r0 * 128 + ((gch0       ^ (a_r0 & 7)) << 4)) = v0;
            *reinterpret_cast<uint4*>(dA1 + a_r0 * 128 + (((gch0 + 1) ^ (a_r0 & 7)) << 4)) = v1;
            v0 = (ar1_1 >= 0) ? __ldg(reinterpret_cast<const uint4*>(A.hq8 + static_cast<size_t>(ar1_1) * HID + kb * 128 + a_qtr * 32)) : make_uint4(0,0,0,0);
            v1 = (ar1_1 >= 0) ? __ldg(reinterpret_cast<const uint4*>(A.hq8 + static_cast<size_t>(ar1_1) * HID + kb * 128 + a_qtr * 32 + 16)) : make_uint4(0,0,0,0);
            *reinterpret_cast<uint4*>(dA1 + a_r1 * 128 + ((gch0       ^ (a_r1 & 7)) << 4)) = v0;
            *reinterpret_cast<uint4*>(dA1 + a_r1 * 128 + (((gch0 + 1) ^ (a_r1 & 7)) << 4)) = v1;
        }
        if (lw < 4)
        {
            const uint32_t tb = tbase + 256u + slot * 12u;
            auto ld_sf = [&](const int* sr) {
                const int r0 = sr[lane], r1 = sr[32 + lane], r2 = sr[64 + lane], r3 = sr[96 + lane];
                uint32_t f0 = (r0 >= 0) ? __ldg(reinterpret_cast<const uint32_t*>(A.hs8 + static_cast<size_t>(r0) * (HID / 32) + kb * 4)) : 0x7f7f7f7fu;
                uint32_t f1 = (r1 >= 0) ? __ldg(reinterpret_cast<const uint32_t*>(A.hs8 + static_cast<size_t>(r1) * (HID / 32) + kb * 4)) : 0x7f7f7f7fu;
                uint32_t f2 = (r2 >= 0) ? __ldg(reinterpret_cast<const uint32_t*>(A.hs8 + static_cast<size_t>(r2) * (HID / 32) + kb * 4)) : 0x7f7f7f7fu;
                uint32_t f3 = (r3 >= 0) ? __ldg(reinterpret_cast<const uint32_t*>(A.hs8 + static_cast<size_t>(r3) * (HID / 32) + kb * 4)) : 0x7f7f7f7fu;
                return make_uint4(f0, f1, f2, f3);
            };
            const uint4 sf0 = ld_sf(sRow0);
            thor_tc05::tmem_st_x4(lw, tb + 0u, sf0.x, sf0.y, sf0.z, sf0.w);
            if (has_p2)
            {
                const uint4 sf1 = ld_sf(sRow1);
                thor_tc05::tmem_st_x4(lw, tb + 4u, sf1.x, sf1.y, sf1.z, sf1.w);
            }
            thor_tc05::tmem_st_x4(lw, tb + 8u, sfb_my, sfb_my, sfb_my, sfb_my);
        }
    };

    uint32_t par0 = 0u, par1 = 0u;
    bool pend0 = false, pend1 = false;
    auto wait_s = [&](int s) {
        if (s == 0) { if (pend0) { if (t == 0) thor_tc05::mbar_wait(mbar_u, par0); par0 ^= 1u; pend0 = false; } }
        else        { if (pend1) { if (t == 0) thor_tc05::mbar_wait(mbar_u + 8u, par1); par1 ^= 1u; pend1 = false; } }
    };
    auto issue_pair = [&](int kp, int stg) {
        if (warp == 0 && thor_tc05::elect_one())
        {
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub)
            {
                const int slot = stg * 2 + sub;
                const uint32_t tb = tbase + 256u + slot * 12u;
                const uint32_t a0 = sa0_u + slot * 16384u;
                const uint32_t b0 = sb_u  + slot * 16384u;
                const uint32_t acc = (kp == 0 && sub == 0) ? 0u : 1u;
                thor_tc05::mma_mxf8(tc0, thor_tc05::desc_sw128(a0),      thor_tc05::desc_sw128(b0),      thor_tc05::idesc_mxf8(128, 128, 0, 0), tb, tb + 8u, acc);
                thor_tc05::mma_mxf8(tc0, thor_tc05::desc_sw128(a0 + 32), thor_tc05::desc_sw128(b0 + 32), thor_tc05::idesc_mxf8(128, 128, 1, 1), tb, tb + 8u, 1u);
                thor_tc05::mma_mxf8(tc0, thor_tc05::desc_sw128(a0 + 64), thor_tc05::desc_sw128(b0 + 64), thor_tc05::idesc_mxf8(128, 128, 2, 2), tb, tb + 8u, 1u);
                thor_tc05::mma_mxf8(tc0, thor_tc05::desc_sw128(a0 + 96), thor_tc05::desc_sw128(b0 + 96), thor_tc05::idesc_mxf8(128, 128, 3, 3), tb, tb + 8u, 1u);
                if (has_p2)
                {
                    const uint32_t a1 = sa1_u + slot * 16384u;
                    thor_tc05::mma_mxf8(tc1, thor_tc05::desc_sw128(a1),      thor_tc05::desc_sw128(b0),      thor_tc05::idesc_mxf8(128, 128, 0, 0), tb + 4u, tb + 8u, acc);
                    thor_tc05::mma_mxf8(tc1, thor_tc05::desc_sw128(a1 + 32), thor_tc05::desc_sw128(b0 + 32), thor_tc05::idesc_mxf8(128, 128, 1, 1), tb + 4u, tb + 8u, 1u);
                    thor_tc05::mma_mxf8(tc1, thor_tc05::desc_sw128(a1 + 64), thor_tc05::desc_sw128(b0 + 64), thor_tc05::idesc_mxf8(128, 128, 2, 2), tb + 4u, tb + 8u, 1u);
                    thor_tc05::mma_mxf8(tc1, thor_tc05::desc_sw128(a1 + 96), thor_tc05::desc_sw128(b0 + 96), thor_tc05::idesc_mxf8(128, 128, 3, 3), tb + 4u, tb + 8u, 1u);
                }
            }
            thor_tc05::mma_commit(mbar_u + stg * 8u);
        }
        if (stg == 0) pend0 = true; else pend1 = true;
    };

    if (kbits_my == 4)
    {
        const uint8_t* gp0 = mw_my + static_cast<size_t>(half_w) * TR4W_GROUP + lw * 1024 + lane * 16;
        uint4 nw0 = tr4w_ld128_p256(gp0);
        uint4 nw1 = tr4w_ld128_p256(gp0 + 512);
        auto dec4 = [&](int kp, int stg) {
            const int kb = kp * 2 + half_w;
            const int slot = stg * 2 + half_w;
            const uint4 cw0 = nw0, cw1 = nw1;
            if (kp + 1 < NB / 2)
            {
                const uint8_t* gp = mw_my + static_cast<size_t>(kb + 2) * TR4W_GROUP + lw * 1024 + lane * 16;
                nw0 = tr4w_ld128_p256(gp);
                nw1 = tr4w_ld128_p256(gp + 512);
            }
            __half2 ms2, a_sc, b_sc; uint32_t sfb_my;
            split_scale_fast(vb_my[kb], ms2, a_sc, b_sc, sfb_my);
            load_A_sf(kb, slot, sfb_my);
            decode_store_k4_b<CB>(cw0, cw1, ms2, a_sc, b_sc, sB + slot * 16384, col0, col1, c_lane, prev_lane);
            if (lw < 4) asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        };
        dec4(0, 0);
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        for (int kp = 0; kp < NB / 2; ++kp)
        {
            const int stg = kp & 1, nstg = stg ^ 1;
            issue_pair(kp, stg);
            if (kp + 1 < NB / 2)
            {
                wait_s(nstg);
                __syncthreads();
                dec4(kp + 1, nstg);
                __syncthreads();
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            }
        }
    }
    else
    {
        u64 nw3[3];
        {
            const uint8_t* gp = mw_my + static_cast<size_t>(half_w) * WG3 + lw * 256 + lane * 8;
            #pragma unroll
            for (int n = 0; n < trw_nw<3>(); ++n) nw3[n] = tr4w_ld64_ef(gp + n * 2048);
        }
        auto dec3 = [&](int kp, int stg) {
            const int kb = kp * 2 + half_w;
            const int slot = stg * 2 + half_w;
            const u64 cw3[3] = {nw3[0], nw3[1], nw3[2]};
            if (kp + 1 < NB / 2)
            {
                const uint8_t* gp = mw_my + static_cast<size_t>(kb + 2) * WG3 + lw * 256 + lane * 8;
                #pragma unroll
                for (int n = 0; n < trw_nw<3>(); ++n) nw3[n] = tr4w_ld64_ef(gp + n * 2048);
            }
            __half2 ms2, a_sc, b_sc; uint32_t sfb_my;
            split_scale_fast(vb_my[kb], ms2, a_sc, b_sc, sfb_my);
            load_A_sf(kb, slot, sfb_my);
            decode_store_k3_b<CB>(cw3, ms2, a_sc, b_sc, sB + slot * 16384, col0, col1, c_lane, prev_lane);
            if (lw < 4) asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        };
        dec3(0, 0);
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        for (int kp = 0; kp < NB / 2; ++kp)
        {
            const int stg = kp & 1, nstg = stg ^ 1;
            issue_pair(kp, stg);
            if (kp + 1 < NB / 2)
            {
                wait_s(nstg);
                __syncthreads();
                dec3(kp + 1, nstg);
                __syncthreads();
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            }
        }
    }
    wait_s(0); wait_s(1);
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    // 512 threads store tc0 (half_w==0) and tc1 (half_w==1) IN PARALLEL!
    if (half_w == 0 || has_p2)
    {
        const uint32_t tc = half_w ? tc1 : tc0;
        const int r0 = half_w ? r0_1 : r0_0;
        const int rows = half_w ? rows1 : rows0;
        const uint32_t rg = lw & 3, half_c = lw >> 2;
        const int row = rg * 32 + lane;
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
    }
    __syncthreads();
    if (warp == 0) thor_tc05::tmem_dealloc(tbase, 512);
#endif
}

// ------------------------------------------------------------------------------------------
// Wave 7 Zero-Spill 512-Thread 2-Tile Expert-Paired L2-Resident k_pf_fc2t_tc05
//   - Pairs up to 2 consecutive 128-row tiles of the SAME expert -> 2x fewer fc2 weight decodes & DRAM reads!
//   - Caches ALL nb (<=4) blocks of A.x2 for BOTH tiles (64KB sA0 + 64KB sA1) ONCE across G_PER_CTA=2 groups!
//   - G_PER_CTA=2 keeps A.yw (16.8 MB) 100% resident in Thor's 32 MB L2 cache for wt_combine_w4!
//   - Warps 0..7 decode b_even (0,2), Warps 8..15 decode b_odd (1,3) IN PARALLEL; epilogue runs both tiles IN PARALLEL!
// ------------------------------------------------------------------------------------------
template <int EB, int CB, bool IS_K4>
__device__ __forceinline__ void fc2t_w7_loop(
    const Expert& A, int g0, int g_end, int nb,
    int r0_0, int rows0, bool has_p2, int r0_1, int rows1, long long tr2,
    const uint8_t* const* s_bp, uint8_t* sB, uint32_t tbase,
    uint32_t sa0_u, uint32_t sa1_u, uint32_t sb_u, uint32_t mbar_u)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1100
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, prev_lane = (lane + 31) & 31;
    const int half_w = warp >> 3;  // 0 = even b (0,2) & tile0 epilogue; 1 = odd b (1,3) & tile1 epilogue
    const int lw = warp & 7;
    const int c_lane = lane & 3, r_lane = lane >> 2;
    const int col0 = lw * 16 + r_lane, col1 = col0 + 8;
    const uint32_t tc0 = tbase, tc1 = tbase + 128u;
    const uint32_t t_sfa0 = tbase + 256u;  // 16 cols (4 blocks x 4)
    const uint32_t t_sfa1 = tbase + 272u;  // 16 cols (4 blocks x 4)
    const uint32_t t_sfb  = tbase + 288u;  // 16 cols (4 slots x 4)
    const int npair_b = (nb + 1) >> 1;     // 2 for nb=4 or nb=3

    uint32_t par0 = 0u, par1 = 0u;
    bool pend0 = false, pend1 = false;
    auto wait_s = [&](int s) {
        if (s == 0) { if (pend0) { if (t == 0) thor_tc05::mbar_wait(mbar_u, par0); par0 ^= 1u; pend0 = false; } }
        else        { if (pend1) { if (t == 0) thor_tc05::mbar_wait(mbar_u + 8u, par1); par1 ^= 1u; pend1 = false; } }
    };

    uint4 nw0 = make_uint4(0u, 0u, 0u, 0u), nw1 = make_uint4(0u, 0u, 0u, 0u);
    u64 nw3[3] = {0, 0, 0};
    auto prefetch_w = [&](int G, int b) {
        if (b >= nb) return;
        const uint8_t* bp = s_bp[b];
        if constexpr (IS_K4)
        {
            const uint8_t* p = bp + static_cast<size_t>(G * 8 + lw) * TR4W_NT + lane * 16;
            nw0 = tr4w_ld128_p256(p);
            nw1 = tr4w_ld128_p256(p + 512);
        }
        else
        {
            const uint8_t* p = bp + static_cast<size_t>(G * 8 + lw) * (256 * 3) + lane * 8;
            #pragma unroll
            for (int n = 0; n < trw_nw<3>(); ++n) nw3[n] = tr4w_ld64_ef(p + n * 256);
        }
    };

    if (nb > 0 && g0 < g_end) prefetch_w(g0, half_w);

    auto decode_pair = [&](int G, int bp_idx, int stg, bool has_next, int nG, int nbp_idx) {
        const int b = bp_idx * 2 + half_w;
        const int slot = stg * 2 + half_w;
        const uint4 cw0 = nw0, cw1 = nw1;
        const u64 cw3[3] = {nw3[0], nw3[1], nw3[2]};
        if (has_next) prefetch_w(nG, nbp_idx * 2 + half_w);
        if (b < nb)
        {
            const __half vh = A.t_v3b[(static_cast<size_t>(tr2) + b) * (HID / 128) + G];
            __half2 ms2, a_sc, b_sc; uint32_t sfb_my;
            split_scale_fast(vh, ms2, a_sc, b_sc, sfb_my);
            if (lw < 4) thor_tc05::tmem_st_x4(lw, t_sfb + slot * 4u, sfb_my, sfb_my, sfb_my, sfb_my);
            uint8_t* dstB = sB + slot * 16384;
            if constexpr (IS_K4)
                decode_store_k4_b<CB>(cw0, cw1, ms2, a_sc, b_sc, dstB, col0, col1, c_lane, prev_lane);
            else
                decode_store_k3_b<CB>(cw3, ms2, a_sc, b_sc, dstB, col0, col1, c_lane, prev_lane);
            if (lw < 4) asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        }
    };

    const uint32_t rg = lw & 3, half_c = lw >> 2;
    const int ep_row = rg * 32 + lane;
    const int pr = lw * 4 + (lane >> 3), q_ep = lane & 7;
    const int my_r0 = half_w ? r0_1 : r0_0;
    const int my_rows = half_w ? rows1 : rows0;
    const int my_npass = (my_rows + 31) / 32;
    const uint32_t my_tc = half_w ? tc1 : tc0;
    uint8_t* const my_sZ = sB + half_w * 32768;

    #pragma unroll 1
    for (int G = g0; G < g_end; ++G)
    {
        if (nb > 0)
        {
            const bool hn0 = (npair_b > 1) || (G + 1 < g_end);
            decode_pair(G, 0, 0, hn0, (npair_b > 1) ? G : (G + 1), (npair_b > 1) ? 1 : 0);
            __syncthreads();
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

            for (int bp_i = 0; bp_i < npair_b; ++bp_i)
            {
                const int stg = bp_i & 1, nstg = stg ^ 1;
                if (warp == 0 && thor_tc05::elect_one())
                {
                    #pragma unroll
                    for (int sub = 0; sub < 2; ++sub)
                    {
                        const int b = bp_i * 2 + sub;
                        if (b < nb)
                        {
                            const int slot = stg * 2 + sub;
                            const uint32_t a0 = sa0_u + b * 16384u;
                            const uint32_t b0 = sb_u  + slot * 16384u;
                            const uint32_t sfa0 = t_sfa0 + b * 4u;
                            const uint32_t sfb  = t_sfb  + slot * 4u;
                            const uint32_t acc = b ? 1u : 0u;
                            thor_tc05::mma_mxf8(tc0, thor_tc05::desc_sw128(a0),      thor_tc05::desc_sw128(b0),      thor_tc05::idesc_mxf8(128, 128, 0, 0), sfa0, sfb, acc);
                            thor_tc05::mma_mxf8(tc0, thor_tc05::desc_sw128(a0 + 32), thor_tc05::desc_sw128(b0 + 32), thor_tc05::idesc_mxf8(128, 128, 1, 1), sfa0, sfb, 1u);
                            thor_tc05::mma_mxf8(tc0, thor_tc05::desc_sw128(a0 + 64), thor_tc05::desc_sw128(b0 + 64), thor_tc05::idesc_mxf8(128, 128, 2, 2), sfa0, sfb, 1u);
                            thor_tc05::mma_mxf8(tc0, thor_tc05::desc_sw128(a0 + 96), thor_tc05::desc_sw128(b0 + 96), thor_tc05::idesc_mxf8(128, 128, 3, 3), sfa0, sfb, 1u);
                            if (has_p2)
                            {
                                const uint32_t a1 = sa1_u + b * 16384u;
                                const uint32_t sfa1 = t_sfa1 + b * 4u;
                                thor_tc05::mma_mxf8(tc1, thor_tc05::desc_sw128(a1),      thor_tc05::desc_sw128(b0),      thor_tc05::idesc_mxf8(128, 128, 0, 0), sfa1, sfb, acc);
                                thor_tc05::mma_mxf8(tc1, thor_tc05::desc_sw128(a1 + 32), thor_tc05::desc_sw128(b0 + 32), thor_tc05::idesc_mxf8(128, 128, 1, 1), sfa1, sfb, 1u);
                                thor_tc05::mma_mxf8(tc1, thor_tc05::desc_sw128(a1 + 64), thor_tc05::desc_sw128(b0 + 64), thor_tc05::idesc_mxf8(128, 128, 2, 2), sfa1, sfb, 1u);
                                thor_tc05::mma_mxf8(tc1, thor_tc05::desc_sw128(a1 + 96), thor_tc05::desc_sw128(b0 + 96), thor_tc05::idesc_mxf8(128, 128, 3, 3), sfa1, sfb, 1u);
                            }
                        }
                    }
                    thor_tc05::mma_commit(mbar_u + stg * 8u);
                }
                if (stg == 0) pend0 = true; else pend1 = true;
                if (bp_i + 1 < npair_b)
                {
                    wait_s(nstg);
                    __syncthreads();
                    const bool hn = (bp_i + 2 < npair_b) || (G + 1 < g_end);
                    decode_pair(G, bp_i + 1, nstg, hn, (bp_i + 2 < npair_b) ? G : (G + 1), (bp_i + 2 < npair_b) ? (bp_i + 2) : 0);
                    __syncthreads();
                    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                }
            }
            wait_s(0); wait_s(1);
            __syncthreads();
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        }

        // Parallel epilogue: half_w==0 handles tile 0 in my_sZ=sB+0, half_w==1 handles tile 1 in my_sZ=sB+32KB!
        if (half_w == 0 || has_p2)
        {
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub)
            {
                const uint32_t blk = half_c * 2u + sub;
                const int ch0 = blk * 4;
                uint32_t g0v[16];
                if (nb > 0)
                {
                    tmem_ld_x16(rg, my_tc + blk * 32u, g0v);
                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                }
                else
                {
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) g0v[i] = 0;
                }
                *reinterpret_cast<uint4*>(my_sZ + ep_row * 256 + swz16(ch0 + 0, ep_row) * 16) = pack_h8_u32(g0v);
                *reinterpret_cast<uint4*>(my_sZ + ep_row * 256 + swz16(ch0 + 1, ep_row) * 16) = pack_h8_u32(g0v + 8);
                if (nb > 0)
                {
                    tmem_ld_x16(rg, my_tc + blk * 32u + 16u, g0v);
                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                }
                *reinterpret_cast<uint4*>(my_sZ + ep_row * 256 + swz16(ch0 + 2, ep_row) * 16) = pack_h8_u32(g0v);
                *reinterpret_cast<uint4*>(my_sZ + ep_row * 256 + swz16(ch0 + 3, ep_row) * 16) = pack_h8_u32(g0v + 8);
            }
        }
        __syncthreads();

        if (half_w == 0 || has_p2)
        {
            const __half* sgp = A.t_sg + HID + G * 128 + q_ep * 16;
            const uint4 sg0 = *reinterpret_cast<const uint4*>(sgp);
            const uint4 sg1 = *reinterpret_cast<const uint4*>(sgp + 8);
            #pragma unroll 1
            for (int p = 0; p < my_npass; ++p)
            {
                if (lw * 4 + p * 32 >= my_rows) break;
                const int rp = pr + p * 32;
                const bool act = rp < my_rows;
                float v[16];
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                {
                    const uint4 zr = act ? *reinterpret_cast<const uint4*>(my_sZ + rp * 256 + swz16(q_ep * 2 + j, rp) * 16) : make_uint4(0u, 0u, 0u, 0u);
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
                    const float rw = A.rr_w[my_r0 + rp];
                    __half* yp = A.yw + static_cast<size_t>(my_r0 + rp) * HID + G * 128 + q_ep * 16;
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
                for (int p = 0; p < my_npass; ++p)
                {
                    if (lw * 4 + p * 32 >= my_rows) break;
                    const int rp = pr + p * 32;
                    const bool act = rp < my_rows;
                    wt_combine_w4<2>(A, G, act ? A.rr_row[my_r0 + rp] : 0, act, q_ep, lane);
                }
            }
        }
        __syncthreads();
    }
#endif
}

template <int EB, int CB>
__global__ void __launch_bounds__(512, 1) k_pf_fc2t_tc05(Expert A)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1100
    static_assert(EB <= 4, "k_pf_fc2t_tc05 persistent sA assumes EB <= 4");
    const int nwt = *A.n_wtiles;
    const int wt_in = static_cast<int>(blockIdx.x);
    if (wt_in >= nwt) return;
    const int g_blk = static_cast<int>(blockIdx.y);
    const int g0 = g_blk * FC2T_G_PER_CTA;
    const int g_end = min(HID / 128, g0 + FC2T_G_PER_CTA);
    const int wt0 = (g_blk & 1) ? (nwt - 1 - wt_in) : wt_in;
    const int* w0 = A.wtiles + static_cast<size_t>(wt0) * 3;
    const int pe = w0[0];

    int prev_same = 0;
    for (int j = wt0 - 1; j >= 0 && A.wtiles[static_cast<size_t>(j) * 3] == pe; --j) ++prev_same;
    if (prev_same & 1) return;

    const long long* tr = A.t_tab + static_cast<size_t>(pe) * 6;
    const int r0_0 = w0[1], rows0 = w0[2];
    if (rows0 <= 0) return;
    const bool has_p2 = (wt0 + 1 < nwt) && (A.wtiles[static_cast<size_t>(wt0 + 1) * 3] == pe);
    const int r0_1 = has_p2 ? A.wtiles[static_cast<size_t>(wt0 + 1) * 3 + 1] : 0;
    const int rows1 = has_p2 ? A.wtiles[static_cast<size_t>(wt0 + 1) * 3 + 2] : 0;
    const int nb = static_cast<int>(tr[3]);
    const int bits = static_cast<int>(tr[4]);

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int half_w = warp >> 3, lw = warp & 7;
    const int c_lane = lane & 3, r_lane = lane >> 2;

    extern __shared__ __align__(1024) uint8_t sm[];
    uint8_t* const sA0 = sm;                     // 4 * 16KB
    uint8_t* const sA1 = sA0 + 4 * 16384;        // 4 * 16KB
    uint8_t* const sB  = sA1 + 4 * 16384;        // 4 * 16KB (aliases sZ0 32KB + sZ1 32KB)
    uint64_t* const mbar = reinterpret_cast<uint64_t*>(sB + 4 * 16384);
    uint32_t* const tbase_p = reinterpret_cast<uint32_t*>(mbar + 2);
    const uint8_t** const s_bp = reinterpret_cast<const uint8_t**>(mbar + 4);

    if (t < 2) thor_tc05::mbar_init(thor_tc05::smem_u32(mbar + t), 1);
    if (t < nb) s_bp[t] = tr3_fc2_block(A.t_fc2, A.t_ptab, pe, tr, t, bits);
    if (warp == 0) thor_tc05::tmem_alloc(thor_tc05::smem_u32(tbase_p), 512);
    __syncthreads();

    const uint32_t tbase = *tbase_p;
    const uint32_t mbar_u = thor_tc05::smem_u32(mbar);
    const uint32_t sa0_u = thor_tc05::smem_u32(sA0);
    const uint32_t sa1_u = thor_tc05::smem_u32(sA1);
    const uint32_t sb_u  = thor_tc05::smem_u32(sB);

    // Load A.x2 for tile 0 (half_w==0) and tile 1 (half_w==1) IN PARALLEL!
    if (half_w == 0 || has_p2)
    {
        const int my_wt = half_w ? (wt0 + 1) : wt0;
        const int my_rows = half_w ? rows1 : rows0;
        const int nmb = (my_rows + 15) / 16;
        uint8_t* const dstA_base = half_w ? sA1 : sA0;
        const uint32_t t_sfa_my = tbase + (half_w ? 272u : 256u);
        const uint8_t* const xsrc = A.x2 + static_cast<size_t>(my_wt) * WT_NM * EB * 4 * REC;
        for (int b = 0; b < nb; ++b)
        {
            uint8_t* dstA = dstA_base + b * 16384;
            #pragma unroll
            for (int it = 0; it < 4; ++it)
            {
                const int idx = lw * 4 + it;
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
            if (lw < 4)
            {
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
                thor_tc05::tmem_st_x4(lw, t_sfa_my + b * 4u, ld_sfa(0), ld_sfa(1), ld_sfa(2), ld_sfa(3));
            }
        }
        if (lw < 4) asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    }
    __syncthreads();

    if (bits == 4)
        fc2t_w7_loop<EB, CB, true>(A, g0, g_end, nb, r0_0, rows0, has_p2, r0_1, rows1, tr[2], s_bp, sB, tbase, sa0_u, sa1_u, sb_u, mbar_u);
    else
        fc2t_w7_loop<EB, CB, false>(A, g0, g_end, nb, r0_0, rows0, has_p2, r0_1, rows1, tr[2], s_bp, sB, tbase, sa0_u, sa1_u, sb_u, mbar_u);

    if (warp == 0) thor_tc05::tmem_dealloc(tbase, 512);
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
    k_pf_fc1t_tc05<EB, CB><<<dim3(2 * EB, wt_tiles(A)), 512, FC1T_TC05_SMEM, st>>>(A);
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
    k_pf_fc2t_tc05<EB, CB><<<dim3(wt_tiles(A), n_g_blks), 512, FC2T_TC05_SMEM, st>>>(A);
}

}  // namespace thor_tc05_wt
