#pragma once
// Native Jetson AGX Thor Blackwell (sm_110a) 5th-Gen tcgen05 FP16 UMMA indexer score kernel.
// Drop-in replacement for pf_attn_opt::idx_score_ptx_n64 (prefill-opt.cuh), gated by THOR_TC05_IDX=1.
//   - Shape per UMMA wave: M=128 (4 query rows x 32 heads), N=128 keys, K=128 (8 x K16 FP16->FP32)
//   - 258 TFLOPS FP16 hardware peak (5.8x Thor warp-MMA), 2 CTAs/SM (96.6 KB SMEM, 256 TMEM cols)
//   - Zero-SMEM butterfly reduce-scatter across 32 lanes (1 shfl + 1 add per key, 100% coalesced stores)
//   - Causal upper-triangular early-skip (skips UMMA entirely when t0 > max_pos of the 4-row group)

namespace thor_tc05_idx {

using ga::half;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1100
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp16_cg(uint32_t dst, const void* src, bool pred) {
    if (pred) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
    else asm volatile("st.shared.v4.u32 [%0], {0,0,0,0};\n" :: "r"(dst) : "memory");
}
__device__ __forceinline__ uint64_t desc_sw128(uint32_t smem_ptr) {
    return uint64_t((smem_ptr >> 4) & 0x3FFFu) | (1ull << 16) | (64ull << 32) | (1ull << 46) | (2ull << 61);
}
__device__ __forceinline__ constexpr uint32_t idesc_f16(int M, int N, int a_trans = 0, int b_trans = 0) {
    return (1u << 4)
         | (uint32_t(a_trans & 1) << 15)
         | (uint32_t(b_trans & 1) << 16)
         | ((uint32_t(N >> 3) & 0x3Fu) << 17)
         | ((uint32_t(M >> 4) & 0x1Fu) << 24);
}
__device__ __forceinline__ void mbar_init(uint32_t m, uint32_t c = 1) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(m), "r"(c) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t m, uint32_t par) {
    asm volatile("{\n .reg .pred p;\n IDX_TC05_W:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 10000000;\n @!p bra IDX_TC05_W;\n}"
                 :: "r"(m), "r"(par) : "memory");
}
__device__ __forceinline__ void tmem_alloc(uint32_t dst, uint32_t ncols) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(dst), "r"(ncols) : "memory");
}
__device__ __forceinline__ void tmem_dealloc(uint32_t tbase, uint32_t ncols) {
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tbase), "r"(ncols) : "memory");
}
__device__ __forceinline__ void tmem_ld_x16(uint32_t warp, uint32_t tcol, uint32_t (&r)[16]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                   "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15])
                 : "r"(((32u * warp) << 16) | tcol) : "memory");
}
__device__ __forceinline__ uint32_t elect_one() {
    uint32_t ep;
    asm volatile("{\n .reg .pred p;\n elect.sync _|p, -1;\n selp.u32 %0, 1, 0, p;\n}" : "=r"(ep));
    return ep;
}
__device__ __forceinline__ void mma_f16(uint32_t tc, uint64_t da, uint64_t db, uint32_t idesc, uint32_t acc) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %4, 0;\n"
                 "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}"
                 :: "r"(tc), "l"(da), "l"(db), "r"(idesc), "r"(acc) : "memory");
}
__device__ __forceinline__ void mma_commit(uint32_t m) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(m) : "memory");
}
#endif

constexpr size_t IDX_TC05_SMEM = 3 * 32768 + 128 * 4 + 64;  // 98,880 B -> 2 CTAs/SM on Thor 228 KB SMEM

__global__ void __launch_bounds__(128, 2) idx_score_tc05_n128(
    G6Attn a, int start, int n, int RG,
    const half* __restrict__ q, const float* __restrict__ weight,
    const half* __restrict__ keys, const float* __restrict__ scales,
    float* __restrict__ scores)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1100
    extern __shared__ __align__(1024) uint8_t sm[];
    uint8_t* const sB = sm;                                  // 32768 B: 2 halves x [128 keys][128 B] SWIZZLE_128B
    uint8_t* const sA = sB + 32768;                          // 2 * 32768 B: double-buffered 4 qrows x 32 heads x 128 halfs
    float* const sSc = reinterpret_cast<float*>(sA + 65536); // 512 B: 128 key scales
    uint64_t* const mbar = reinterpret_cast<uint64_t*>(sSc + 128);
    uint32_t* const tbase_p = reinterpret_cast<uint32_t*>(mbar + 2);

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int rbeg = blockIdx.y * RG, rend = min(n, rbeg + RG);
    const int t0 = blockIdx.x * 128;

    if (tid < 2) mbar_init(smem_u32(mbar + tid), 1);
    if (warp == 0) tmem_alloc(smem_u32(tbase_p), 256);

    // Load 128 keys x 128 halfs into sB (2 contiguous 128B-swizzled halves of 16KB each) + 128 scales.
    const uint32_t sb_u32 = smem_u32(sB);
    #pragma unroll
    for (int u = 0; u < 16; ++u) {
        const int idx = tid + u * 128;        // 0..2047 (128 keys x 16 chunks of 16B)
        const int krow = idx >> 4;            // 0..127
        const int ch = idx & 15;              // 0..15 (kh = ch >> 3, c = ch & 7)
        const int kh = ch >> 3, c = ch & 7;
        const int key = t0 + krow;
        const uint32_t dst = sb_u32 + kh * 16384u + krow * 128u + ((c ^ (krow & 7)) << 4);
        cp16_cg(dst, keys + (int64_t)key * 128 + ch * 8, key < a.context);
    }
    sSc[tid] = (t0 + tid < a.context) ? __ldg(scales + t0 + tid) : 0.f;
    asm volatile("cp.async.commit_group;\n" ::: "memory");

    const int ng = (rend - rbeg + 3) >> 2;
    const uint32_t sa_u32 = smem_u32(sA);

    auto load_q_grp = [&](int g, int buf) {
        const uint32_t dst_base = sa_u32 + buf * 32768u;
        const int row0 = rbeg + g * 4;
        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            const int idx = tid + u * 128;    // 0..2047 (128 rows x 16 chunks of 16B)
            const int mrow = idx >> 4;        // 0..127 = (r_off * 32 + head)
            const int ch = idx & 15;
            const int kh = ch >> 3, c = ch & 7;
            const int r = row0 + (mrow >> 5);
            const uint32_t dst = dst_base + kh * 16384u + mrow * 128u + ((c ^ (mrow & 7)) << 4);
            cp16_cg(dst, q + ((int64_t)r * 32 + (mrow & 31)) * 128 + ch * 8, r < rend);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    auto grp_all_masked = [&](int g) -> bool {
        const int row0 = rbeg + g * 4;
        int max_p = -1;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (row0 + k < rend) {
                const int p = __ldg(a.positions + start + row0 + k);
                if (p > max_p) max_p = p;
            }
        }
        return t0 > max_p;
    };

    auto fill_masked = [&](int g) {
        const int row = rbeg + g * 4 + warp;
        if (row < rend) {
            float* sc_row = scores + (int64_t)row * a.context + t0;
            #pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                if (t0 + blk * 32 + lane < a.context) sc_row[blk * 32 + lane] = -INFINITY;
            }
        }
    };

    // Wait for B + tmem_alloc before entering group loop.
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();
    const uint32_t tbase = *tbase_p;
    const uint32_t mbar_u32 = smem_u32(mbar);
    constexpr uint32_t ID = idesc_f16(128, 128, 0, 0);
    const uint64_t db0 = desc_sw128(sb_u32);
    const uint64_t db1 = desc_sw128(sb_u32 + 16384u);

    auto issue_mma = [&](int buf, uint32_t tc) {
        if (warp == 0 && elect_one()) {
            const uint32_t a0 = sa_u32 + buf * 32768u;
            const uint64_t da0 = desc_sw128(a0);
            const uint64_t da1 = desc_sw128(a0 + 16384u);
            mma_f16(tc, da0 + 0, db0 + 0, ID, 0u);
            mma_f16(tc, da0 + 2, db0 + 2, ID, 1u);
            mma_f16(tc, da0 + 4, db0 + 4, ID, 1u);
            mma_f16(tc, da0 + 6, db0 + 6, ID, 1u);
            mma_f16(tc, da1 + 0, db1 + 0, ID, 1u);
            mma_f16(tc, da1 + 2, db1 + 2, ID, 1u);
            mma_f16(tc, da1 + 4, db1 + 4, ID, 1u);
            mma_f16(tc, da1 + 6, db1 + 6, ID, 1u);
            mma_commit(mbar_u32 + buf * 8u);
        }
    };

    auto epilogue_grp = [&](int g, uint32_t tc) {
        const int row = rbeg + g * 4 + warp;
        if (row >= rend) return;
        const int pos = __ldg(a.positions + start + row);
        float* sc_row = scores + (int64_t)row * a.context + t0;
        if (t0 > pos) {
            #pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                if (t0 + blk * 32 + lane < a.context) sc_row[blk * 32 + lane] = -INFINITY;
            }
            return;
        }
        const float w_mine = __ldg(weight + (int64_t)row * 32 + lane);
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            uint32_t v0[16], v1[16];
            tmem_ld_x16(warp, tc + blk * 32u, v0);
            tmem_ld_x16(warp, tc + blk * 32u + 16u, v1);
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            float x[32];
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                x[i]      = fmaxf(__uint_as_float(v0[i]), 0.f) * w_mine;
                x[i + 16] = fmaxf(__uint_as_float(v1[i]), 0.f) * w_mine;
            }
            // Butterfly reduce-scatter across 32 lanes: lane l receives sum over all 32 heads for key (blk*32 + l).
            {
                const bool hi = (lane & 16) != 0;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const float send = hi ? x[i] : x[i + 16];
                    const float keep = hi ? x[i + 16] : x[i];
                    x[i] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
                }
            }
            {
                const bool hi = (lane & 8) != 0;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float send = hi ? x[i] : x[i + 8];
                    const float keep = hi ? x[i + 8] : x[i];
                    x[i] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
                }
            }
            {
                const bool hi = (lane & 4) != 0;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float send = hi ? x[i] : x[i + 4];
                    const float keep = hi ? x[i + 4] : x[i];
                    x[i] = keep + __shfl_xor_sync(0xffffffffu, send, 4);
                }
            }
            {
                const bool hi = (lane & 2) != 0;
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const float send = hi ? x[i] : x[i + 2];
                    const float keep = hi ? x[i + 2] : x[i];
                    x[i] = keep + __shfl_xor_sync(0xffffffffu, send, 2);
                }
            }
            const bool hi1 = (lane & 1) != 0;
            float sum = (hi1 ? x[1] : x[0]) + __shfl_xor_sync(0xffffffffu, hi1 ? x[0] : x[1], 1);
            const int k_local = blk * 32 + lane;
            const int key = t0 + k_local;
            if (key < a.context) {
                sum *= sSc[k_local];
                if (key > pos) sum = -INFINITY;
                else if (!isfinite(sum)) { ga::error(a, 4); sum = -INFINITY; }
                sc_row[k_local] = sum;
            }
        }
    };

    // Find active (non-causal-masked) groups and pipeline 2-stage A + 2-slot TMEM.
    int cur_g = -1, next_g = 0;
    auto find_next = [&](int from) -> int {
        for (int g = from; g < ng; ++g) {
            if (!grp_all_masked(g)) return g;
            fill_masked(g);
        }
        return -1;
    };

    cur_g = find_next(0);
    if (cur_g < 0) {
        __syncthreads();
        if (warp == 0) tmem_dealloc(tbase, 256);
        return;
    }

    int slot = 0;
    uint32_t par[2] = {0u, 0u};
    load_q_grp(cur_g, slot);
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    issue_mma(slot, tbase + slot * 128u);

    next_g = find_next(cur_g + 1);
    while (next_g >= 0) {
        const int nslot = slot ^ 1;
        // Overlap: load next_g into nslot while cur_g UMMA runs on slot!
        load_q_grp(next_g, nslot);
        // Wait for cur_g UMMA, then overlap cur_g epilogue with next_g UMMA!
        if (tid == 0) mbar_wait(mbar_u32 + slot * 8u, par[slot]);
        par[slot] ^= 1u;
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        issue_mma(nslot, tbase + nslot * 128u);
        epilogue_grp(cur_g, tbase + slot * 128u);
        __syncthreads();
        cur_g = next_g;
        slot = nslot;
        next_g = find_next(cur_g + 1);
    }

    if (tid == 0) mbar_wait(mbar_u32 + slot * 8u, par[slot]);
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    epilogue_grp(cur_g, tbase + slot * 128u);
    __syncthreads();
    if (warp == 0) tmem_dealloc(tbase, 256);
#endif
}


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

inline int enabled() {
    static int v = -1;
    if (v < 0) {
        const char* e = std::getenv("THOR_TC05_IDX");
        v = (e && e[0]) ? std::atoi(e) : 0;
    }
    return v;
}

static inline cudaError_t launch_idx_tc05(
    G6Attn a, int start, int n,
    const half* q, const float* weight, const half* keys, const float* scales,
    float* scores, cudaStream_t st)
{
    if (n <= 0 || a.context <= 0) return cudaSuccess;
    static const bool once = []() {
        cudaFuncSetAttribute(idx_score_tc05_n128, cudaFuncAttributeMaxDynamicSharedMemorySize, int(IDX_TC05_SMEM));
        cudaFuncSetAttribute(idx_score_tc05_n128, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        return true;
    }();
    (void)once;
    const int RG = (a.context >= 65536) ? 128 : 64;
    idx_score_tc05_n128<<<dim3((a.context + 127) / 128, (n + RG - 1) / RG), 128, IDX_TC05_SMEM, st>>>(
        a, start, n, RG, q, weight, keys, scales, scores);
    return cudaGetLastError();
}

}  // namespace thor_tc05_idx
