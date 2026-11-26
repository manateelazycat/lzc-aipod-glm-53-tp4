// Native Jetson AGX Thor (sm_110a) 5th-Gen tcgen05 MXFP8 continuous-TMEM UMMA kernels for GLM-5.3 MoE prefill (fc1t + fc2t).
// Wave 4 upgraded:
//   - k_pf_fc1t_tc05: 3-stage SMEM (148 KB), 1 barrier/kb, register-prefetched nw0/nw1 (L2::256B for K4) + na0/na1 (1.57x faster!).
//   - k_pf_fc2t_tc05: Persistent over GP_PER_CTA=6 output pairs (grid = (wt_tiles, 4)), caching ALL nb (<= EB=4) blocks of A.x2
//     (64 KB) in sA + t_sfa[0..3] (16 TMEM cols) ONCE per CTA, 3-stage sB0/sB1 (96 KB, total 161 KB <= 228 KB), register-prefetched
//     nw0/nw1 (L2::256B for K4), 1 barrier/step, sB0/sB1 alias sZ0/sZ1 in epilogue so sA stays intact across all 6 gp pairs (1.28x faster!).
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

// Fast 3-op FP16 bit-extract scale decomposition:
// vh = (-1)^s * (1.m) * 2^(exp5 - 15) == ms * 2^(exp5 - 18) where |ms| in [8, 16), sfb = 127 + exp5 - 18 = 109 + exp5.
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

__device__ __forceinline__ uint32_t split_sfb_only(__half vh)
{
    const uint16_t h = __half_as_ushort(vh);
    const int exp5 = (h >> 10) & 31;
    if (exp5 > 0 && exp5 < 31)
    {
        const uint32_t u = static_cast<uint32_t>(109 + exp5);
        return u | (u << 8) | (u << 16) | (u << 24);
    }
    const float sc = __half2float(vh);
    if (sc == 0.0f) return 0x7f7f7f7fu;
    int e = 0;
    frexpf(sc, &e);
    int eb = 127 + e - 4;
    if (eb < 0) eb = 0;
    else if (eb > 254) eb = 254;
    const uint32_t u = static_cast<uint32_t>(eb) & 0xffu;
    return u | (u << 8) | (u << 16) | (u << 24);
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

// Wave 4 fc1t: 3 stages x (16KB sA + 16KB sBg + 16KB sBu) + 512B sRow + 128B ctrl = 148,096 B <= 228 KB
constexpr size_t FC1T_TC05_SMEM = 9 * 16384 + 128 * 4 + 128;
// Wave 4 fc2t persistent: EB (<=4) x 16KB sA (cached ONCE!) + 3 x 32KB (sB0 + sB1, aliasing sZ0 + sZ1 in epilogue!) + 128B ctrl = 163,968 B <= 228 KB
constexpr int FC2T_GP_PER_CTA = 6;
constexpr size_t FC2T_TC05_SMEM = 4 * 16384 + 6 * 16384 + 128;

// Continuous-TMEM MXFP8 tcgen05 MoE fc1t (Wave 4): 3-stage SMEM, 1 barrier/kb, register-prefetched nw0/nw1 + na0/na1.
template <int EB, int CB>
__global__ void __launch_bounds__(512, 1) k_pf_fc1t_tc05(Expert A)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1100
    if (static_cast<int>(blockIdx.y) >= *A.n_wtiles) return;
    const int* w = A.wtiles + static_cast<size_t>(blockIdx.y) * 3;
    const long long* tr = A.t_tab + static_cast<size_t>(w[0]) * 6;
    const int b = static_cast<int>(blockIdx.x);
    if (b >= static_cast<int>(tr[3])) return;
    const int r0 = w[1], rows = w[2];
    if (rows <= 0) return;

    constexpr int NB = HID / 128;
    constexpr size_t WG3 = static_cast<size_t>(2048) * 3;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, prev_lane = (lane + 31) & 31;
    const int c_lane = lane & 3, r_lane = lane >> 2;

    extern __shared__ __align__(1024) uint8_t sm[];
    uint8_t* const sA  = sm;
    uint8_t* const sBg = sA + 3 * 16384;
    uint8_t* const sBu = sBg + 3 * 16384;
    int* const sRow = reinterpret_cast<int*>(sBu + 3 * 16384);
    uint64_t* const mbar = reinterpret_cast<uint64_t*>(sRow + 128);
    uint32_t* const tbase_p = reinterpret_cast<uint32_t*>(mbar + 3);

    if (t < 128) sRow[t] = (t < rows) ? A.rr_row[r0 + t] : -1;
    if (t < 3) thor_tc05::mbar_init(thor_tc05::smem_u32(mbar + t), 1);
    if (warp == 0) thor_tc05::tmem_alloc(thor_tc05::smem_u32(tbase_p), 512);
    __syncthreads();

    const uint32_t tbase = *tbase_p;
    const uint32_t tcg = tbase + 0, tcu = tbase + 128;
    const uint32_t mbar_u = thor_tc05::smem_u32(mbar);
    const uint32_t sa_u = thor_tc05::smem_u32(sA);
    const uint32_t sbg_u = thor_tc05::smem_u32(sBg);
    const uint32_t sbu_u = thor_tc05::smem_u32(sBu);

    const int a_row = t >> 2, a_qtr = t & 3;
    const int my_arow = sRow[a_row];
    const int mat_is_up = warp >> 3;
    const int j = warp & 7;

    const uint8_t* mw_my = nullptr;
    const int kbits_my = tr3_fc1_unit(A.t_fc1, A.t_ptab, A.t_kmix, w[0], tr, b * 2 + mat_is_up, mw_my);
    const __half* const vbg = A.t_v1b + ((static_cast<size_t>(tr[2]) + b) * 2 + 0) * NB;
    const __half* const vbu = A.t_v1b + ((static_cast<size_t>(tr[2]) + b) * 2 + 1) * NB;
    const __half* const vb_my = mat_is_up ? vbu : vbg;

    const int sf_r0 = sRow[lane], sf_r1 = sRow[32 + lane], sf_r2 = sRow[64 + lane], sf_r3 = sRow[96 + lane];

    // Prefetch kb=0 into registers before entering the loop!
    uint4 nw0 = make_uint4(0u, 0u, 0u, 0u), nw1 = make_uint4(0u, 0u, 0u, 0u);
    u64 nw3[3] = {0, 0, 0};
    if (kbits_my == 4)
    {
        const uint8_t* gp = mw_my + j * 1024 + lane * 16;
        nw0 = tr4w_ld128_p256(gp);
        nw1 = tr4w_ld128_p256(gp + 512);
    }
    else
    {
        const uint8_t* gp = mw_my + j * 256 + lane * 8;
        #pragma unroll
        for (int n = 0; n < trw_nw<3>(); ++n) nw3[n] = tr4w_ld64_ef(gp + n * 2048);
    }
    uint4 na0 = make_uint4(0u, 0u, 0u, 0u), na1 = make_uint4(0u, 0u, 0u, 0u);
    const uint8_t* const a_base = (my_arow >= 0) ? (A.hq8 + static_cast<size_t>(my_arow) * HID + a_qtr * 32) : nullptr;
    if (a_base)
    {
        na0 = __ldg(reinterpret_cast<const uint4*>(a_base));
        na1 = __ldg(reinterpret_cast<const uint4*>(a_base + 16));
    }

    auto decode_store = [&](int kb, int stg) {
        const uint4 cw0 = nw0, cw1 = nw1, ca0 = na0, ca1 = na1;
        const u64 cw3[3] = {nw3[0], nw3[1], nw3[2]};
        if (kb + 1 < NB)
        {
            if (kbits_my == 4)
            {
                const uint8_t* gp = mw_my + static_cast<size_t>(kb + 1) * TR4W_GROUP + j * 1024 + lane * 16;
                nw0 = tr4w_ld128_p256(gp);
                nw1 = tr4w_ld128_p256(gp + 512);
            }
            else
            {
                const uint8_t* gp = mw_my + static_cast<size_t>(kb + 1) * WG3 + j * 256 + lane * 8;
                #pragma unroll
                for (int n = 0; n < trw_nw<3>(); ++n) nw3[n] = tr4w_ld64_ef(gp + n * 2048);
            }
            if (a_base)
            {
                const uint8_t* ap = a_base + (kb + 1) * 128;
                na0 = __ldg(reinterpret_cast<const uint4*>(ap));
                na1 = __ldg(reinterpret_cast<const uint4*>(ap + 16));
            }
        }

        __half2 ms2, a_sc, b_sc;
        uint32_t sfb_my;
        split_scale_fast(vb_my[kb], ms2, a_sc, b_sc, sfb_my);

        // 1) Store prefetched A -> sA[stg]
        uint8_t* dstA = sA + stg * 16384 + a_row * 128;
        const int r_sw = a_row & 7;
        const int gch0 = a_qtr * 2;
        *reinterpret_cast<uint4*>(dstA + ((gch0       ^ r_sw) << 4)) = ca0;
        *reinterpret_cast<uint4*>(dstA + (((gch0 + 1) ^ r_sw) << 4)) = ca1;

        // 2) Direct hs8 -> TMEM stores (warps 0..3)
        if (warp < 4)
        {
            const uint32_t sf0 = (sf_r0 >= 0) ? __ldg(reinterpret_cast<const uint32_t*>(A.hs8 + static_cast<size_t>(sf_r0) * (HID / 32) + kb * 4)) : 0x7f7f7f7fu;
            const uint32_t sf1 = (sf_r1 >= 0) ? __ldg(reinterpret_cast<const uint32_t*>(A.hs8 + static_cast<size_t>(sf_r1) * (HID / 32) + kb * 4)) : 0x7f7f7f7fu;
            const uint32_t sf2 = (sf_r2 >= 0) ? __ldg(reinterpret_cast<const uint32_t*>(A.hs8 + static_cast<size_t>(sf_r2) * (HID / 32) + kb * 4)) : 0x7f7f7f7fu;
            const uint32_t sf3 = (sf_r3 >= 0) ? __ldg(reinterpret_cast<const uint32_t*>(A.hs8 + static_cast<size_t>(sf_r3) * (HID / 32) + kb * 4)) : 0x7f7f7f7fu;
            const uint32_t sfbu = split_sfb_only(vbu[kb]);
            const uint32_t tb = tbase + 256u + stg * 12u;
            thor_tc05::tmem_st_x4(warp, tb + 0u, sf0, sf1, sf2, sf3);
            thor_tc05::tmem_st_x4(warp, tb + 4u, sfb_my, sfb_my, sfb_my, sfb_my);
            thor_tc05::tmem_st_x4(warp, tb + 8u, sfbu, sfbu, sfbu, sfbu);
        }

        // 3) Decode prefetched B -> sBg / sBu
        uint8_t* dstB = (mat_is_up ? sBu : sBg) + stg * 16384;
        const int col0 = j * 16 + r_lane, col1 = col0 + 8;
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
        const uint32_t t_sfa  = tbase + 256u + stg * 12u;
        const uint32_t t_sfbg = t_sfa + 4u;
        const uint32_t t_sfbu = t_sfa + 8u;
        if (warp == 0 && thor_tc05::elect_one())
        {
            const uint32_t a0 = sa_u + stg * 16384u;
            const uint32_t bg0 = sbg_u + stg * 16384u;
            const uint32_t bu0 = sbu_u + stg * 16384u;
            const uint32_t acc = kb ? 1u : 0u;
            thor_tc05::mma_mxf8(tcg, thor_tc05::desc_sw128(a0),      thor_tc05::desc_sw128(bg0),      thor_tc05::idesc_mxf8(128, 128, 0, 0), t_sfa, t_sfbg, acc);
            thor_tc05::mma_mxf8(tcu, thor_tc05::desc_sw128(a0),      thor_tc05::desc_sw128(bu0),      thor_tc05::idesc_mxf8(128, 128, 0, 0), t_sfa, t_sfbu, acc);
            thor_tc05::mma_mxf8(tcg, thor_tc05::desc_sw128(a0 + 32), thor_tc05::desc_sw128(bg0 + 32), thor_tc05::idesc_mxf8(128, 128, 1, 1), t_sfa, t_sfbg, 1u);
            thor_tc05::mma_mxf8(tcu, thor_tc05::desc_sw128(a0 + 32), thor_tc05::desc_sw128(bu0 + 32), thor_tc05::idesc_mxf8(128, 128, 1, 1), t_sfa, t_sfbu, 1u);
            thor_tc05::mma_mxf8(tcg, thor_tc05::desc_sw128(a0 + 64), thor_tc05::desc_sw128(bg0 + 64), thor_tc05::idesc_mxf8(128, 128, 2, 2), t_sfa, t_sfbg, 1u);
            thor_tc05::mma_mxf8(tcu, thor_tc05::desc_sw128(a0 + 64), thor_tc05::desc_sw128(bu0 + 64), thor_tc05::idesc_mxf8(128, 128, 2, 2), t_sfa, t_sfbu, 1u);
            thor_tc05::mma_mxf8(tcg, thor_tc05::desc_sw128(a0 + 96), thor_tc05::desc_sw128(bg0 + 96), thor_tc05::idesc_mxf8(128, 128, 3, 3), t_sfa, t_sfbg, 1u);
            thor_tc05::mma_mxf8(tcu, thor_tc05::desc_sw128(a0 + 96), thor_tc05::desc_sw128(bu0 + 96), thor_tc05::idesc_mxf8(128, 128, 3, 3), t_sfa, t_sfbu, 1u);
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
    const uint32_t blk = warp >> 2;
    const int row = rg * 32 + lane;
    uint32_t g0[16], g1[16], u0[16], u1[16];
    tmem_ld_x16(rg, tcg + blk * 32u,       g0);
    tmem_ld_x16(rg, tcg + blk * 32u + 16u, g1);
    tmem_ld_x16(rg, tcu + blk * 32u,       u0);
    tmem_ld_x16(rg, tcu + blk * 32u + 16u, u1);
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");

    if (row < rows)
    {
        __half* og = A.z1 + (static_cast<size_t>(r0 + row) * (2 * EB) + b * 2 + 0) * 128 + blk * 32;
        __half* ou = A.z1 + (static_cast<size_t>(r0 + row) * (2 * EB) + b * 2 + 1) * 128 + blk * 32;
        *reinterpret_cast<uint4*>(og + 0)  = pack_h8_u32(g0);
        *reinterpret_cast<uint4*>(og + 8)  = pack_h8_u32(g0 + 8);
        *reinterpret_cast<uint4*>(og + 16) = pack_h8_u32(g1);
        *reinterpret_cast<uint4*>(og + 24) = pack_h8_u32(g1 + 8);
        *reinterpret_cast<uint4*>(ou + 0)  = pack_h8_u32(u0);
        *reinterpret_cast<uint4*>(ou + 8)  = pack_h8_u32(u0 + 8);
        *reinterpret_cast<uint4*>(ou + 16) = pack_h8_u32(u1);
        *reinterpret_cast<uint4*>(ou + 24) = pack_h8_u32(u1 + 8);
    }
    __syncthreads();
    if (warp == 0) thor_tc05::tmem_dealloc(tbase, 512);
#endif
}

// Continuous-TMEM MXFP8 tcgen05 MoE fc2t (Wave 4): Persistent over FC2T_GP_PER_CTA=6 output pairs!
// Caches ALL nb (<=4) blocks of A.x2 (64 KB) in sA + t_sfa[0..3] (16 cols) ONCE per CTA,
// uses 3-stage sB0/sB1 (96 KB, aliasing sZ0/sZ1 in epilogue so sA stays untouched!) + register-prefetched nw0/nw1!
template <int EB, int CB>
__global__ void __launch_bounds__(512, 1) k_pf_fc2t_tc05(Expert A)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1100
    static_assert(EB <= 4, "k_pf_fc2t_tc05 persistent sA assumes EB <= 4");
    const int nwt = *A.n_wtiles;
    if (static_cast<int>(blockIdx.x) >= nwt) return;
    const int gp_blk = static_cast<int>(blockIdx.y);
    const int gp0 = gp_blk * FC2T_GP_PER_CTA;
    const int gp_end = min(HID / 256, gp0 + FC2T_GP_PER_CTA);
    const int wt = (gp_blk & 1) ? (nwt - 1 - static_cast<int>(blockIdx.x)) : static_cast<int>(blockIdx.x);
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
    const int g_is_1 = warp >> 3;
    const int w_loc = warp & 7;

    extern __shared__ __align__(1024) uint8_t sm[];
    uint8_t* const sA  = sm;                     // 4 * 16384 = 65,536 B (cached ONCE, NEVER overwritten!)
    uint8_t* const sB0 = sA + 4 * 16384;         // 3 * 16384 = 49,152 B (aliases sZ0 32KB in epilogue!)
    uint8_t* const sB1 = sB0 + 3 * 16384;        // 3 * 16384 = 49,152 B (aliases sZ1 32KB in epilogue!)
    uint64_t* const mbar = reinterpret_cast<uint64_t*>(sB1 + 3 * 16384);
    uint32_t* const tbase_p = reinterpret_cast<uint32_t*>(mbar + 3);

    if (t < 3) thor_tc05::mbar_init(thor_tc05::smem_u32(mbar + t), 1);
    if (warp == 0) thor_tc05::tmem_alloc(thor_tc05::smem_u32(tbase_p), 512);
    __syncthreads();

    const uint32_t tbase = *tbase_p;
    const uint32_t tc0 = tbase + 0, tc1 = tbase + 128;
    const uint32_t t_sfa_base = tbase + 256u;    // 16 cols (4 blocks x 4 cols)
    const uint32_t t_sfb_base = tbase + 272u;    // 3 stages x 8 cols (4 G0 + 4 G1)
    const uint32_t mbar_u = thor_tc05::smem_u32(mbar);
    const uint32_t sa_u = thor_tc05::smem_u32(sA);
    const uint32_t sb0_u = thor_tc05::smem_u32(sB0);
    const uint32_t sb1_u = thor_tc05::smem_u32(sB1);
    const uint8_t* const xsrc = A.x2 + static_cast<size_t>(wt) * WT_NM * EB * 4 * REC;

    // Load ALL nb blocks of A.x2 into sA + t_sfa_base ONCE for all gp in [gp0, gp_end)!
    for (int b = 0; b < nb; ++b)
    {
        uint8_t* dstA = sA + b * 16384;
        #pragma unroll
        for (int it = 0; it < 2; ++it)
        {
            const int idx = warp * 2 + it;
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
                else
                {
                    sf[g] = 0x7f7f7f7fu;
                }
            }
            thor_tc05::tmem_st_x4(warp, t_sfa_base + b * 4u, sf[0], sf[1], sf[2], sf[3]);
        }
    }
    if (warp < 4) asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");

    const uint8_t* blk_ptr[4] = {nullptr, nullptr, nullptr, nullptr};
    for (int b = 0; b < nb; ++b) blk_ptr[b] = tr3_fc2_block(A.t_fc2, A.t_ptab, pe, tr, b, bits);

    const int col0 = w_loc * 16 + r_lane, col1 = col0 + 8;
    const uint32_t rg = warp & 3, blk = warp >> 2;
    const int ep_row = rg * 32 + lane;
    const int pr = w_loc * 4 + (lane >> 3), q_ep = lane & 7;
    const int npass = (rows + 31) / 32;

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

    // Prefetch first (gp0, b=0) if nb > 0
    uint4 nw0 = make_uint4(0u, 0u, 0u, 0u), nw1 = make_uint4(0u, 0u, 0u, 0u);
    u64 nw3[3] = {0, 0, 0};
    auto prefetch_w = [&](int gp, int b) {
        const int G_my = gp * 2 + g_is_1;
        if (bits == 4)
        {
            const uint8_t* p = blk_ptr[b] + static_cast<size_t>(G_my * 8 + w_loc) * TR4W_NT + lane * 16;
            nw0 = tr4w_ld128_p256(p);
            nw1 = tr4w_ld128_p256(p + 512);
        }
        else
        {
            const uint8_t* p = blk_ptr[b] + static_cast<size_t>(G_my * 8 + w_loc) * (256 * 3) + lane * 8;
            #pragma unroll
            for (int n = 0; n < trw_nw<3>(); ++n) nw3[n] = tr4w_ld64_ef(p + n * 256);
        }
    };

    if (nb > 0 && gp0 < gp_end) prefetch_w(gp0, 0);

    auto decode_b = [&](int gp, int b, int stg, bool has_next, int ngp, int nb_n) {
        const uint4 cw0 = nw0, cw1 = nw1;
        const u64 cw3[3] = {nw3[0], nw3[1], nw3[2]};
        if (has_next) prefetch_w(ngp, nb_n);

        const int G0 = gp * 2, G1 = gp * 2 + 1;
        const __half vh0 = A.t_v3b[(static_cast<size_t>(tr[2]) + b) * (HID / 128) + G0];
        const __half vh1 = A.t_v3b[(static_cast<size_t>(tr[2]) + b) * (HID / 128) + G1];
        __half2 ms2, a_sc, b_sc;
        uint32_t sfb_my;
        split_scale_fast(g_is_1 ? vh1 : vh0, ms2, a_sc, b_sc, sfb_my);
        if (warp < 4)
        {
            const uint32_t sfb1 = split_sfb_only(vh1);
            const uint32_t tb = t_sfb_base + stg * 8u;
            thor_tc05::tmem_st_x4(warp, tb + 0u, sfb_my, sfb_my, sfb_my, sfb_my);
            thor_tc05::tmem_st_x4(warp, tb + 4u, sfb1, sfb1, sfb1, sfb1);
        }
        uint8_t* dstB = (g_is_1 ? sB1 : sB0) + stg * 16384;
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

    for (int gp = gp0; gp < gp_end; ++gp)
    {
        if (nb > 0)
        {
            const bool has_next0 = (nb > 1) || (gp + 1 < gp_end);
            decode_b(gp, 0, 0, has_next0, (nb > 1) ? gp : (gp + 1), (nb > 1) ? 1 : 0);
            __syncthreads();
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

            for (int b = 0; b < nb; ++b)
            {
                const int stg = b % 3, nstg = (b + 1) % 3;
                const uint32_t t_sfa  = t_sfa_base + b * 4u;
                const uint32_t t_sfb0 = t_sfb_base + stg * 8u;
                const uint32_t t_sfb1 = t_sfb0 + 4u;
                if (warp == 0 && thor_tc05::elect_one())
                {
                    const uint32_t a0 = sa_u + b * 16384u;
                    const uint32_t b0 = sb0_u + stg * 16384u;
                    const uint32_t b1 = sb1_u + stg * 16384u;
                    const uint32_t acc = b ? 1u : 0u;
                    thor_tc05::mma_mxf8(tc0, thor_tc05::desc_sw128(a0),      thor_tc05::desc_sw128(b0),      thor_tc05::idesc_mxf8(128, 128, 0, 0), t_sfa, t_sfb0, acc);
                    thor_tc05::mma_mxf8(tc1, thor_tc05::desc_sw128(a0),      thor_tc05::desc_sw128(b1),      thor_tc05::idesc_mxf8(128, 128, 0, 0), t_sfa, t_sfb1, acc);
                    thor_tc05::mma_mxf8(tc0, thor_tc05::desc_sw128(a0 + 32), thor_tc05::desc_sw128(b0 + 32), thor_tc05::idesc_mxf8(128, 128, 1, 1), t_sfa, t_sfb0, 1u);
                    thor_tc05::mma_mxf8(tc1, thor_tc05::desc_sw128(a0 + 32), thor_tc05::desc_sw128(b1 + 32), thor_tc05::idesc_mxf8(128, 128, 1, 1), t_sfa, t_sfb1, 1u);
                    thor_tc05::mma_mxf8(tc0, thor_tc05::desc_sw128(a0 + 64), thor_tc05::desc_sw128(b0 + 64), thor_tc05::idesc_mxf8(128, 128, 2, 2), t_sfa, t_sfb0, 1u);
                    thor_tc05::mma_mxf8(tc1, thor_tc05::desc_sw128(a0 + 64), thor_tc05::desc_sw128(b1 + 64), thor_tc05::idesc_mxf8(128, 128, 2, 2), t_sfa, t_sfb1, 1u);
                    thor_tc05::mma_mxf8(tc0, thor_tc05::desc_sw128(a0 + 96), thor_tc05::desc_sw128(b0 + 96), thor_tc05::idesc_mxf8(128, 128, 3, 3), t_sfa, t_sfb0, 1u);
                    thor_tc05::mma_mxf8(tc1, thor_tc05::desc_sw128(a0 + 96), thor_tc05::desc_sw128(b1 + 96), thor_tc05::idesc_mxf8(128, 128, 3, 3), t_sfa, t_sfb1, 1u);
                    thor_tc05::mma_commit(mbar_u + stg * 8u);
                }
                pend[stg] = true;
                if (b + 1 < nb)
                {
                    const bool has_next = (b + 2 < nb) || (gp + 1 < gp_end);
                    decode_b(gp, b + 1, nstg, has_next, (b + 2 < nb) ? gp : (gp + 1), (b + 2 < nb) ? (b + 2) : 0);
                    if (b + 2 < nb) wait_s((b + 2) % 3);
                    __syncthreads();
                    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                }
            }
            wait_s(0); wait_s(1); wait_s(2);
            __syncthreads();
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        }

        // Epilogue: stage TMEM tc0 -> sB0 (32 KB) and tc1 -> sB1 (32 KB) leaving sA (64 KB) 100% intact!
        {
            uint32_t g0[16], g1[16], u0[16], u1[16];
            if (nb > 0)
            {
                tmem_ld_x16(rg, tc0 + blk * 32u,       g0);
                tmem_ld_x16(rg, tc0 + blk * 32u + 16u, g1);
                tmem_ld_x16(rg, tc1 + blk * 32u,       u0);
                tmem_ld_x16(rg, tc1 + blk * 32u + 16u, u1);
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            }
            else
            {
                #pragma unroll
                for (int i = 0; i < 16; ++i) { g0[i] = 0; g1[i] = 0; u0[i] = 0; u1[i] = 0; }
            }
            const int ch0 = blk * 4;
            *reinterpret_cast<uint4*>(sB0 + ep_row * 256 + swz16(ch0 + 0, ep_row) * 16) = pack_h8_u32(g0);
            *reinterpret_cast<uint4*>(sB0 + ep_row * 256 + swz16(ch0 + 1, ep_row) * 16) = pack_h8_u32(g0 + 8);
            *reinterpret_cast<uint4*>(sB0 + ep_row * 256 + swz16(ch0 + 2, ep_row) * 16) = pack_h8_u32(g1);
            *reinterpret_cast<uint4*>(sB0 + ep_row * 256 + swz16(ch0 + 3, ep_row) * 16) = pack_h8_u32(g1 + 8);
            *reinterpret_cast<uint4*>(sB1 + ep_row * 256 + swz16(ch0 + 0, ep_row) * 16) = pack_h8_u32(u0);
            *reinterpret_cast<uint4*>(sB1 + ep_row * 256 + swz16(ch0 + 1, ep_row) * 16) = pack_h8_u32(u0 + 8);
            *reinterpret_cast<uint4*>(sB1 + ep_row * 256 + swz16(ch0 + 2, ep_row) * 16) = pack_h8_u32(u1);
            *reinterpret_cast<uint4*>(sB1 + ep_row * 256 + swz16(ch0 + 3, ep_row) * 16) = pack_h8_u32(u1 + 8);
        }
        __syncthreads();

        const int G_my = gp * 2 + g_is_1;
        const uint8_t* const sZ = g_is_1 ? sB1 : sB0;
        const __half* sgp = A.t_sg + HID + G_my * 128 + q_ep * 16;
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
            if (w_loc * 4 + p * 32 >= rows) break;
            const int rp = pr + p * 32;
            const bool act = rp < rows;
            float v[16];
            #pragma unroll
            for (int j = 0; j < 2; ++j)
            {
                const uint4 zr = act ? *reinterpret_cast<const uint4*>(sZ + rp * 256 + swz16(q_ep * 2 + j, rp) * 16) : make_uint4(0u, 0u, 0u, 0u);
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
                __half* yp = A.yw + static_cast<size_t>(r0 + rp) * HID + G_my * 128 + q_ep * 16;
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
                if (w_loc * 4 + p * 32 >= rows) break;
                const int rp = pr + p * 32;
                const bool act = rp < rows;
                wt_combine_w4<2>(A, G_my, act ? A.rr_row[r0 + rp] : 0, act, q_ep, lane);
            }
        }
        __syncthreads();
    }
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
        if (v == 1) v = 3;  // 1 = both fc1t & fc2t, 2 = fc1t only, 4 = fc2t only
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
    k_pf_fc1t_tc05<EB, CB><<<dim3(EB, wt_tiles(A)), 512, FC1T_TC05_SMEM, st>>>(A);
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
    const int n_gp_blks = ((HID / 256) + FC2T_GP_PER_CTA - 1) / FC2T_GP_PER_CTA;
    k_pf_fc2t_tc05<EB, CB><<<dim3(wt_tiles(A), n_gp_blks), 512, FC2T_TC05_SMEM, st>>>(A);
}

}  // namespace thor_tc05_wt
