// Realistic GLM-5.3 MoE prefill fc1t benchmark (4096 rows = 25 MB L2-resident hq8, 256 experts x 128 routes)
// Comparing:
//   1. Stock warp mma_mx8 fallback (sm_110a)
//   2. Thor tcgen05 UMMA with overlapped stageA + decodeB + TMEM fold
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>

using u32 = uint32_t;
constexpr int HID = 6144;
constexpr int NB = HID / 128; // 48
constexpr int M_TOKS = 4096;  // 25 MB hq8 (fits in Thor 32 MB L2!)

__device__ __forceinline__ float ue8m0_to_f32(u32 e) {
    const u32 b = e & 0xffu;
    return __uint_as_float(b ? (b << 23) : 0x00400000u);
}
__device__ __forceinline__ void mma_mx8_warp(float (&d)[4], const uint4& a, u32 b0, u32 b1, u32 sa) {
    float t[4];
    const float z = 0.f;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                 : "=f"(t[0]), "=f"(t[1]), "=f"(t[2]), "=f"(t[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "f"(z));
    const u32 lane = threadIdx.x & 31u, base_g = lane & ~3u;
    const float sa0 = ue8m0_to_f32(__shfl_sync(0xffffffffu, sa, base_g));
    const float sa1 = ue8m0_to_f32(__shfl_sync(0xffffffffu, sa, base_g | 1u));
    d[0] = fmaf(t[0], sa0, d[0]); d[1] = fmaf(t[1], sa0, d[1]);
    d[2] = fmaf(t[2], sa1, d[2]); d[3] = fmaf(t[3], sa1, d[3]);
}
__device__ __forceinline__ void fake_tr4_decode(u32 c0, u32 c1, int prev_lane, u32 (&bf)[4]) {
    const u32 b0 = __shfl_sync(0xffffffffu, c0, prev_lane);
    const u32 b1 = __shfl_sync(0xffffffffu, c1, prev_lane);
    auto nib4 = [](u32 w) -> u32 {
        u32 r = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            u32 n = (w >> (i * 8)) & 0x0fu;
            r |= ((((n & 8u) << 4) | 0x30u | (n & 7u)) << (i * 8));
        }
        return r;
    };
    bf[0] = nib4(c0 ^ (b0 >> 4)); bf[1] = nib4(c0 ^ (b0 << 4));
    bf[2] = nib4(c1 ^ (b1 >> 4)); bf[3] = nib4(c1 ^ (b1 << 4));
}
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(static_cast<u32>(__cvta_generic_to_shared(dst))), "l"(src) : "memory");
}
__device__ __forceinline__ void cp4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(static_cast<u32>(__cvta_generic_to_shared(dst))), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_wait0() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ void ldsm4(u32 (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(static_cast<u32>(__cvta_generic_to_shared(p))));
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ uint64_t desc_sw128(uint32_t sp) {
    return uint64_t((sp >> 4) & 0x3FFFu) | (1ull << 16) | (64ull << 32) | (1ull << 46) | (2ull << 61);
}
__device__ __forceinline__ uint32_t idesc_mxf8(int M, int N, int a_sf, int b_sf) {
    return ((b_sf & 3u) << 4) | (((N >> 3) & 0x3Fu) << 17) | (1u << 23) | (((M >> 4) & 0x1Fu) << 24) | ((a_sf & 3u) << 29);
}
__device__ __forceinline__ void mbar_init(uint32_t m, uint32_t c = 1) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(m), "r"(c) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t m, uint32_t par) {
    asm volatile("{\n .reg .pred p;\n L_W:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 10000000;\n @!p bra L_W;\n}"
                 :: "r"(m), "r"(par) : "memory");
}
__device__ __forceinline__ void tmem_alloc(uint32_t dst, uint32_t ncols) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(dst), "r"(ncols) : "memory");
}
__device__ __forceinline__ void tmem_dealloc(uint32_t tbase, uint32_t ncols) {
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tbase), "r"(ncols) : "memory");
}
__device__ __forceinline__ uint32_t elect_one() {
    uint32_t ep;
    asm volatile("{\n .reg .pred p;\n elect.sync _|p, -1;\n selp.u32 %0, 1, 0, p;\n}" : "=r"(ep));
    return ep;
}
__device__ __forceinline__ void mma_mxf8(uint32_t tc, uint64_t da, uint64_t db, uint32_t idesc,
                                         uint32_t tsfa, uint32_t tsfb, uint32_t acc) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %6, 0;\n"
                 "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X [%0], %1, %2, %3, [%4], [%5], p;\n}"
                 :: "r"(tc), "l"(da), "l"(db), "r"(idesc), "r"(tsfa), "r"(tsfb), "r"(acc) : "memory");
}
__device__ __forceinline__ void mma_commit(uint32_t m) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(m) : "memory");
}
__device__ __forceinline__ void tmem_st_x4(uint32_t warp, uint32_t tcol, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1,%2,%3,%4};"
                 :: "r"(((32u * warp) << 16) | tcol), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void tmem_ld_x16(uint32_t warp, uint32_t tcol, uint32_t (&r)[16]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
                 : "=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]),"=r"(r[4]),"=r"(r[5]),"=r"(r[6]),"=r"(r[7]),
                   "=r"(r[8]),"=r"(r[9]),"=r"(r[10]),"=r"(r[11]),"=r"(r[12]),"=r"(r[13]),"=r"(r[14]),"=r"(r[15])
                 : "r"(((32u * warp) << 16) | tcol) : "memory");
}
__device__ __forceinline__ void tmem_st_x16(uint32_t warp, uint32_t tcol, const uint32_t (&r)[16]) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%16], {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15};"
                 :: "r"(r[0]),"r"(r[1]),"r"(r[2]),"r"(r[3]),"r"(r[4]),"r"(r[5]),"r"(r[6]),"r"(r[7]),
                    "r"(r[8]),"r"(r[9]),"r"(r[10]),"r"(r[11]),"r"(r[12]),"r"(r[13]),"r"(r[14]),"r"(r[15]),
                    "r"(((32u * warp) << 16) | tcol) : "memory");
}
__device__ __forceinline__ uint4 ld128_ef(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::evict_first.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__global__ void __launch_bounds__(512, 1)
k_fc1_warp(const uint8_t* __restrict__ hq8, const uint8_t* __restrict__ hs8,
           const int* __restrict__ rr_row, const uint8_t* __restrict__ W,
           const __half* __restrict__ v1b, __half* __restrict__ out, int ntiles) {
    const int tile = blockIdx.y;
    if (tile >= ntiles) return;
    const int t = threadIdx.x, lane = t & 31, warp = (t >> 5) & 7, half = t >> 8;
    const int prev_lane = (lane + 31) & 31, srow = (lane >> 2) + ((lane & 1) ? 8 : 0);

    extern __shared__ __align__(1024) uint8_t sm[];
    uint8_t* sA = sm;
    uint8_t* sS = sA + 2 * 16384;
    int* sRow = reinterpret_cast<int*>(sS + 2 * 512);
    if (t < 128) sRow[t] = rr_row[tile * 128 + t];
    __syncthreads();

    const uint8_t* w_base = W + (size_t(tile) * 2 + half) * NB * 8192 + (warp * 2) * 512 + lane * 16;
    const __half* vb = v1b + (size_t(tile) * 2 + half) * NB;

    float acc[8][2][4] = {};
    uint4 nw0 = ld128_ef(w_base), nw1 = ld128_ef(w_base + 512);
    auto stage = [&](int kb) {
        uint8_t* a = sA + (kb & 1) * 16384;
        #pragma unroll
        for (int ch = t; ch < 8 * 128; ch += 512) {
            const int r = ch >> 3, k = ch & 7;
            cp16(a + r * 128 + ((k ^ (r & 7)) << 4), hq8 + size_t(sRow[r]) * HID + kb * 128 + k * 16);
        }
        if (t < 128) cp4(sS + (kb & 1) * 512 + t * 4, hs8 + size_t(sRow[t]) * (HID / 32) + kb * 4);
        cp_commit();
    };
    stage(0);
    float cprev = 1.f;
    for (int kb = 0; kb < NB; ++kb) {
        cp_wait0(); __syncthreads();
        if (kb + 1 < NB) stage(kb + 1);
        const uint4 cw0 = nw0, cw1 = nw1;
        if (kb + 1 < NB) {
            const uint8_t* gp = w_base + size_t(kb + 1) * 8192;
            nw0 = ld128_ef(gp); nw1 = ld128_ef(gp + 512);
        }
        const float c = __half2float(vb[kb]);
        if (c == 0.f) continue;
        if (c != cprev) {
            const float f = cprev / c;
            for (int mb = 0; mb < 8; ++mb) for (int h = 0; h < 2; ++h) for (int i = 0; i < 4; ++i) acc[mb][h][i] *= f;
        }
        cprev = c;
        const uint8_t* xs = sA + (kb & 1) * 16384;
        const uint8_t* ss = sS + (kb & 1) * 512;
        const u32 w4[8] = {cw0.x, cw0.y, cw0.z, cw0.w, cw1.x, cw1.y, cw1.z, cw1.w};
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            u32 bf[4]; fake_tr4_decode(w4[2 * s], w4[2 * s + 1], prev_lane, bf);
            #pragma unroll
            for (int mb = 0; mb < 8; ++mb) {
                const int Rl = mb * 16 + (lane & 15), ch = 2 * s + (lane >> 4);
                u32 a[4]; ldsm4(a, xs + Rl * 128 + ((ch ^ (Rl & 7)) << 4));
                const u32 sa = ss[(mb * 16 + srow) * 4 + s];
                mma_mx8_warp(acc[mb][0], make_uint4(a[0], a[1], a[2], a[3]), bf[0], bf[1], sa);
                mma_mx8_warp(acc[mb][1], make_uint4(a[0], a[1], a[2], a[3]), bf[2], bf[3], sa);
            }
        }
    }
    const int c = lane & 3, r = lane >> 2;
    __half* ob = out + (size_t(tile) * 2 + half) * 128 * 128;
    for (int mb = 0; mb < 8; ++mb) for (int h = 0; h < 2; ++h) {
        const int col = warp * 16 + h * 8 + 2 * c, row = mb * 16 + r;
        ob[row * 128 + col] = __float2half(acc[mb][h][0] * cprev);
        ob[row * 128 + col + 1] = __float2half(acc[mb][h][1] * cprev);
        ob[(row + 8) * 128 + col] = __float2half(acc[mb][h][2] * cprev);
        ob[(row + 8) * 128 + col + 1] = __float2half(acc[mb][h][3] * cprev);
    }
}

// Pipelined Thor tcgen05 UMMA: 512 threads (16 warps):
//   Half 0 (warps 0..7): gate weights decode + UMMA + TMEM fold (warps 0..3)
//   Half 1 (warps 8..15): up weights decode + stageA!
// Wait: even cleaner with 256 threads (8 warps):
//   While UMMA_gate(kb) runs asynchronously on tensor pipe, warps 0..7 decode UP(kb) into sBu!
//   While UMMA_up(kb) runs asynchronously on tensor pipe, warps 0..7 decode GATE(kb+1) into sBg[(kb+1)&1] + stageA(kb+1)!
//   ZERO idle tensor pipe AND ZERO idle decode warps!!
__global__ void __launch_bounds__(256, 1)
k_fc1_tc05_pipe(const uint8_t* __restrict__ hq8, const uint8_t* __restrict__ hs8,
                const int* __restrict__ rr_row, const uint8_t* __restrict__ W,
                const __half* __restrict__ v1b, __half* __restrict__ out, int ntiles) {
    const int tile = blockIdx.y;
    if (tile >= ntiles) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, prev_lane = (lane + 31) & 31;

    extern __shared__ __align__(1024) uint8_t sm[];
    uint8_t* sA  = sm;                     // 2 * 16384
    uint8_t* sBg = sA + 2 * 16384;         // 2 * 16384
    uint8_t* sBu = sBg + 2 * 16384;        // 1 * 16384 (only 1 buffer needed! decoded while gate UMMA runs!)
    uint8_t* sS  = sBu + 16384;            // 2 * 512
    int* sRow    = reinterpret_cast<int*>(sS + 2 * 512);
    uint64_t* mbar = reinterpret_cast<uint64_t*>(sRow + 128);
    uint32_t* tbase_p = reinterpret_cast<uint32_t*>(mbar + 4);

    if (t < 128) sRow[t] = rr_row[tile * 128 + t];
    if (t < 4) mbar_init(smem_u32(mbar + t), 1);
    if (warp == 0) tmem_alloc(smem_u32(tbase_p), 512);
    __syncthreads();
    const uint32_t tbase = *tbase_p;
    const uint32_t tc_ag = tbase + 0, tc_au = tbase + 128, tc_tmp = tbase + 256;
    const uint32_t tc_sfa = tbase + 384, tc_sfb = tbase + 392;
    if (warp < 4) tmem_st_x4(warp, tc_sfb, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu);

    const uint8_t* wg_base = W + (size_t(tile) * 2 + 0) * NB * 8192 + (warp * 2) * 512 + lane * 16;
    const uint8_t* wu_base = W + (size_t(tile) * 2 + 1) * NB * 8192 + (warp * 2) * 512 + lane * 16;
    const __half* vbg = v1b + (size_t(tile) * 2 + 0) * NB;
    const __half* vbu = v1b + (size_t(tile) * 2 + 1) * NB;

    auto stageA = [&](int kb) {
        uint8_t* a = sA + (kb & 1) * 16384;
        #pragma unroll
        for (int ch = t; ch < 8 * 128; ch += 256) {
            const int r = ch >> 3, k = ch & 7;
            cp16(a + r * 128 + ((k ^ (r & 7)) << 4), hq8 + size_t(sRow[r]) * HID + kb * 128 + k * 16);
        }
        if (t < 128) cp4(sS + (kb & 1) * 512 + t * 4, hs8 + size_t(sRow[t]) * (HID / 32) + kb * 4);
        cp_commit();
    };
    auto decodeB = [&](uint4 cw0, uint4 cw1, uint8_t* dstB) {
        const u32 w4[8] = {cw0.x, cw0.y, cw0.z, cw0.w, cw1.x, cw1.y, cw1.z, cw1.w};
        const int col0 = warp * 16 + (lane >> 2), col1 = col0 + 8, kq = (lane & 3) * 4;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            u32 bf[4]; fake_tr4_decode(w4[2 * s], w4[2 * s + 1], prev_lane, bf);
            const int ch0 = 2 * s, ch1 = 2 * s + 1;
            *reinterpret_cast<u32*>(dstB + col0 * 128 + ((ch0 ^ (col0 & 7)) << 4) + kq) = bf[0];
            *reinterpret_cast<u32*>(dstB + col0 * 128 + ((ch1 ^ (col0 & 7)) << 4) + kq) = bf[1];
            *reinterpret_cast<u32*>(dstB + col1 * 128 + ((ch0 ^ (col1 & 7)) << 4) + kq) = bf[2];
            *reinterpret_cast<u32*>(dstB + col1 * 128 + ((ch1 ^ (col1 & 7)) << 4) + kq) = bf[3];
        }
    };

    stageA(0);
    uint4 nwg0 = ld128_ef(wg_base), nwg1 = ld128_ef(wg_base + 512);
    uint4 nwu0 = ld128_ef(wu_base), nwu1 = ld128_ef(wu_base + 512);
    decodeB(nwg0, nwg1, sBg);
    nwg0 = ld128_ef(wg_base + 8192); nwg1 = ld128_ef(wg_base + 8192 + 512);

    uint32_t par_g = 0, par_u = 0;
    const uint32_t id0 = idesc_mxf8(128, 128, 0, 0), id1 = idesc_mxf8(128, 128, 1, 1);
    const uint32_t id2 = idesc_mxf8(128, 128, 2, 2), id3 = idesc_mxf8(128, 128, 3, 3);
    const uint64_t dbu0 = desc_sw128(smem_u32(sBu));

    for (int kb = 0; kb < NB; ++kb) {
        const int stg = kb & 1;
        cp_wait0();
        __syncthreads();
        const uint32_t sfa_col = tc_sfa + stg * 4;
        if (warp < 4) {
            const uint32_t sv = *reinterpret_cast<const uint32_t*>(sS + stg * 512 + (warp * 32 + lane) * 4);
            tmem_st_x4(warp, sfa_col, sv, sv, sv, sv);
            asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        }
        __syncthreads();

        // Launch GATE UMMA asynchronously!
        const uint64_t da0 = desc_sw128(smem_u32(sA + stg * 16384));
        const uint64_t dbg0 = desc_sw128(smem_u32(sBg + stg * 16384));
        if (warp == 0 && elect_one()) {
            mma_mxf8(tc_tmp, da0 + 0, dbg0 + 0, id0, sfa_col, tc_sfb, 0);
            mma_mxf8(tc_tmp, da0 + 2, dbg0 + 2, id1, sfa_col, tc_sfb, 1);
            mma_mxf8(tc_tmp, da0 + 4, dbg0 + 4, id2, sfa_col, tc_sfb, 1);
            mma_mxf8(tc_tmp, da0 + 6, dbg0 + 6, id3, sfa_col, tc_sfb, 1);
            mma_commit(smem_u32(mbar + 0));
        }
        // OVERLAP: While GATE UMMA runs on Tensor Core, decode UP(kb) into sBu AND prefetch UP(kb+1)!!
        decodeB(nwu0, nwu1, sBu);
        if (kb + 1 < NB) {
            const uint8_t* pu = wu_base + size_t(kb + 1) * 8192;
            nwu0 = ld128_ef(pu); nwu1 = ld128_ef(pu + 512);
        }
        mbar_wait(smem_u32(mbar + 0), par_g);
        par_g ^= 1;

        if (warp < 4) {
            const float cg = __half2float(vbg[kb]);
            #pragma unroll
            for (int c = 0; c < 128; c += 16) {
                uint32_t tv[16], av[16];
                tmem_ld_x16(warp, tc_tmp + c, tv);
                if (kb > 0) tmem_ld_x16(warp, tc_ag + c, av);
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                #pragma unroll
                for (int i = 0; i < 16; ++i)
                    av[i] = __float_as_uint(__uint_as_float(tv[i]) * cg + (kb > 0 ? __uint_as_float(av[i]) : 0.f));
                tmem_st_x16(warp, tc_ag + c, av);
            }
            asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        }
        __syncthreads();

        // Launch UP UMMA asynchronously!
        if (warp == 0 && elect_one()) {
            mma_mxf8(tc_tmp, da0 + 0, dbu0 + 0, id0, sfa_col, tc_sfb, 0);
            mma_mxf8(tc_tmp, da0 + 2, dbu0 + 2, id1, sfa_col, tc_sfb, 1);
            mma_mxf8(tc_tmp, da0 + 4, dbu0 + 4, id2, sfa_col, tc_sfb, 1);
            mma_mxf8(tc_tmp, da0 + 6, dbu0 + 6, id3, sfa_col, tc_sfb, 1);
            mma_commit(smem_u32(mbar + 1));
        }
        // OVERLAP: While UP UMMA runs on Tensor Core, stageA(kb+1) + decode GATE(kb+1) + prefetch GATE(kb+2)!!
        if (kb + 1 < NB) {
            stageA(kb + 1);
            decodeB(nwg0, nwg1, sBg + ((kb + 1) & 1) * 16384);
            if (kb + 2 < NB) {
                const uint8_t* pg = wg_base + size_t(kb + 2) * 8192;
                nwg0 = ld128_ef(pg); nwg1 = ld128_ef(pg + 512);
            }
        }
        mbar_wait(smem_u32(mbar + 1), par_u);
        par_u ^= 1;

        if (warp < 4) {
            const float cu = __half2float(vbu[kb]);
            #pragma unroll
            for (int c = 0; c < 128; c += 16) {
                uint32_t tv[16], av[16];
                tmem_ld_x16(warp, tc_tmp + c, tv);
                if (kb > 0) tmem_ld_x16(warp, tc_au + c, av);
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                #pragma unroll
                for (int i = 0; i < 16; ++i)
                    av[i] = __float_as_uint(__uint_as_float(tv[i]) * cu + (kb > 0 ? __uint_as_float(av[i]) : 0.f));
                tmem_st_x16(warp, tc_au + c, av);
            }
            asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        }
        __syncthreads();
    }

    if (warp < 4) {
        const int row = warp * 32 + lane;
        __half* og = out + (size_t(tile) * 2 + 0) * 128 * 128 + row * 128;
        __half* ou = out + (size_t(tile) * 2 + 1) * 128 * 128 + row * 128;
        for (int c = 0; c < 128; c += 16) {
            uint32_t vg[16], vu[16];
            tmem_ld_x16(warp, tc_ag + c, vg);
            tmem_ld_x16(warp, tc_au + c, vu);
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            uint4 g0, g1, u0, u1;
            auto pack8 = [](const uint32_t* v) -> uint4 {
                auto p2 = [](uint32_t a, uint32_t b) -> uint32_t {
                    __half2 h = __floats2half2_rn(__uint_as_float(a), __uint_as_float(b));
                    return *reinterpret_cast<uint32_t*>(&h);
                };
                return make_uint4(p2(v[0],v[1]), p2(v[2],v[3]), p2(v[4],v[5]), p2(v[6],v[7]));
            };
            g0 = pack8(vg); g1 = pack8(vg + 8);
            u0 = pack8(vu); u1 = pack8(vu + 8);
            *reinterpret_cast<uint4*>(og + c) = g0;
            *reinterpret_cast<uint4*>(og + c + 8) = g1;
            *reinterpret_cast<uint4*>(ou + c) = u0;
            *reinterpret_cast<uint4*>(ou + c + 8) = u1;
        }
    }
    __syncthreads();
    if (warp == 0) tmem_dealloc(tbase, 512);
}

int main() {
    const int NTILES = 256;
    const size_t szA = size_t(M_TOKS) * HID;
    const size_t szS = size_t(M_TOKS) * (HID / 32);
    const size_t szR = size_t(NTILES) * 128;
    const size_t szW = size_t(NTILES) * 2 * NB * 8192;
    const size_t szV = size_t(NTILES) * 2 * NB;
    const size_t szO = size_t(NTILES) * 2 * 128 * 128;

    uint8_t *dA, *dS, *dW;
    int *dR;
    __half *dV, *dO1, *dO2;
    cudaMalloc(&dA, szA); cudaMalloc(&dS, szS); cudaMalloc(&dR, szR * sizeof(int));
    cudaMalloc(&dW, szW); cudaMalloc(&dV, szV * sizeof(__half));
    cudaMalloc(&dO1, szO * sizeof(__half)); cudaMalloc(&dO2, szO * sizeof(__half));

    std::vector<uint8_t> hA(szA), hS(szS), hW(szW);
    std::vector<int> hR(szR);
    std::vector<__half> hV(szV);
    srand(42);
    for (size_t i = 0; i < szA; ++i) hA[i] = uint8_t(((rand() & 1) << 7) | 0x30 | (rand() & 7));
    for (size_t i = 0; i < szS; ++i) hS[i] = uint8_t(125 + (rand() % 5));
    for (size_t i = 0; i < szR; ++i) hR[i] = rand() % M_TOKS;
    for (size_t i = 0; i < szW; ++i) hW[i] = uint8_t(rand() & 0xff);
    for (size_t i = 0; i < szV; ++i) hV[i] = __float2half((rand() & 1 ? 1.f : -1.f) * (0.5f + (rand() % 10) * 0.1f));

    cudaMemcpy(dA, hA.data(), szA, cudaMemcpyHostToDevice);
    cudaMemcpy(dS, hS.data(), szS, cudaMemcpyHostToDevice);
    cudaMemcpy(dR, hR.data(), szR * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dW, hW.data(), szW, cudaMemcpyHostToDevice);
    cudaMemcpy(dV, hV.data(), szV * sizeof(__half), cudaMemcpyHostToDevice);

    const size_t sm1 = 2 * 16384 + 2 * 512 + 512;
    const size_t sm2 = 5 * 16384 + 2 * 512 + 512 + 64;
    cudaFuncSetAttribute(k_fc1_tc05_pipe, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sm2));

    k_fc1_warp<<<dim3(1, NTILES), 512, sm1>>>(dA, dS, dR, dW, dV, dO1, NTILES);
    k_fc1_tc05_pipe<<<dim3(1, NTILES), 256, sm2>>>(dA, dS, dR, dW, dV, dO2, NTILES);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) { printf("CUDA ERR: %s\n", cudaGetErrorString(err)); return 1; }

    std::vector<__half> o1(szO), o2(szO);
    cudaMemcpy(o1.data(), dO1, szO * sizeof(__half), cudaMemcpyDeviceToHost);
    cudaMemcpy(o2.data(), dO2, szO * sizeof(__half), cudaMemcpyDeviceToHost);
    int diffs = 0; double max_abs = 0;
    for (size_t i = 0; i < szO; ++i) {
        double d = fabs(double(__half2float(o1[i])) - double(__half2float(o2[i])));
        if (d > 0) diffs++;
        if (d > max_abs) max_abs = d;
    }
    printf("Realistic L2-resident 4096-tok MoE fc1t (256 tiles x 2 x 128 x 128):\n");
    printf("  Correctness: max_abs=%.6g (diffs=%d/%zu, sample: warp=%.4f tc05=%.4f)\n",
           max_abs, diffs, szO, __half2float(o1[0]), __half2float(o2[0]));

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    const double flops = 2.0 * NTILES * 2.0 * 128.0 * 128.0 * HID;
    const int ITERS = 10;

    cudaEventRecord(e0);
    for (int i = 0; i < ITERS; ++i) k_fc1_warp<<<dim3(1, NTILES), 512, sm1>>>(dA, dS, dR, dW, dV, dO1, NTILES);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms_warp = 0; cudaEventElapsedTime(&ms_warp, e0, e1); ms_warp /= ITERS;

    cudaEventRecord(e0);
    for (int i = 0; i < ITERS; ++i) k_fc1_tc05_pipe<<<dim3(1, NTILES), 256, sm2>>>(dA, dS, dR, dW, dV, dO2, NTILES);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms_tc05 = 0; cudaEventElapsedTime(&ms_tc05, e0, e1); ms_tc05 /= ITERS;

    printf("  Stock warp mma_mx8  : %.3f ms (%.1f TFLOPS)\n", ms_warp, flops / (ms_warp * 1e9));
    printf("  Thor tc05 pipelined : %.3f ms (%.1f TFLOPS) -> %.2fx speedup!\n", ms_tc05, flops / (ms_tc05 * 1e9), ms_warp / ms_tc05);
    return 0;
}
