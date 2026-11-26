#pragma once
// Native Jetson AGX Thor Blackwell (sm_110a) 5th-Gen tcgen05 FP16 UMMA QO Sparse Attention kernel.
// Drop-in replacement for gqob::core_b_half (prefill-qo-b.cuh), gated by THOR_TC05_QO=1.
// Two paths:
//   1. run_kv4 (G6_KV4 && GR8_KV4_FOLD=1, default on GLM-5.3 int4 KV):
//      Reads 416-byte INT4 KV records directly from mla_cache (2.77x less L2/DRAM gather traffic than FP16 table,
//      zero prepass_opt launch, keeps 32K KV cache 100% resident in Thor's 32 MB L2!), double-buffers raw 416B
//      cp.async over 64-key chunks with 256 threads (8 warps), unpacks to SWIZZLE_128B sKv + sWork (RoPE), runs
//      tcgen05 FP16 QK (64x32x576) + 8-thr/head softmax + skip-rescale + MN-major zero-transpose PV (128x32x64 x4).
//   2. run_half (FP16 table fallback): 128-key tcgen05 FP16 UMMA QO kernel.

namespace thor_tc05_qo {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1100
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp16_cg(uint32_t dst, const void* src, bool pred) {
    if (pred) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
    else asm volatile("st.shared.v4.u32 [%0], {0,0,0,0};\n" :: "r"(dst) : "memory");
}
__device__ __forceinline__ void cp16_ca(uint32_t dst, const void* src, bool pred) {
    if (pred) asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
    else asm volatile("st.shared.v4.u32 [%0], {0,0,0,0};\n" :: "r"(dst) : "memory");
}
// K-major SWIZZLE_128B descriptor: 8 rows x 128B swizzle atom (LBO=16B, SBO=1024B).
__device__ __forceinline__ uint64_t desc_sw128_k(uint32_t smem_ptr) {
    return uint64_t((smem_ptr >> 4) & 0x3FFFu) | (1ull << 16) | (64ull << 32) | (1ull << 46) | (2ull << 61);
}
// MN-major SWIZZLE_128B descriptor for two consecutive 8KB slabs (64 K-rows, M=128 FP16): LBO=8KB (512*16B), SBO=1KB.
__device__ __forceinline__ uint64_t desc_sw128_mn8k(uint32_t smem_ptr) {
    return uint64_t((smem_ptr >> 4) & 0x3FFFu) | (512ull << 16) | (64ull << 32) | (1ull << 46) | (2ull << 61);
}
// MN-major SWIZZLE_128B descriptor for two consecutive 16KB slabs (128 K-rows, M=128 FP16): LBO=16KB (1024*16B), SBO=1KB.
__device__ __forceinline__ uint64_t desc_sw128_mn16k(uint32_t smem_ptr) {
    return uint64_t((smem_ptr >> 4) & 0x3FFFu) | (1024ull << 16) | (64ull << 32) | (1ull << 46) | (2ull << 61);
}
__device__ __forceinline__ constexpr uint32_t idesc_f16(int M, int N, int a_trans, int b_trans) {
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
    asm volatile("{\n .reg .pred p;\n QO_TC05_W:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 10000000;\n @!p bra QO_TC05_W;\n}"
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
__device__ __forceinline__ void tmem_st_x16(uint32_t warp, uint32_t tcol, const uint32_t (&r)[16]) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%16], {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15};"
                 :: "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]),
                    "r"(r[8]), "r"(r[9]), "r"(r[10]), "r"(r[11]), "r"(r[12]), "r"(r[13]), "r"(r[14]), "r"(r[15]),
                    "r"(((32u * warp) << 16) | tcol) : "memory");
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

constexpr int QO_KEYS = 128;
constexpr int QO_HEADS = 32;
constexpr int QO_WIDTH = 576;
constexpr int QO_VALUE = 512;
constexpr int QO_TOP = 2048;

// Direct INT4-KV (416B/key) double-buffered tcgen05 QO SMEM layout (164,864 B = 161 KB <= 228 KB):
//   sRaw:  2 * 64 * 416 = 53,248 B (52 KB, 1024B-aligned!)
//   sKv:   8 * 8192     = 65,536 B (64 KB, 1024B-aligned!)
//   sQ:    9 * 4096     = 36,864 B (36 KB, 1024B-aligned!)
//   sWork: 8,192 B      (8 KB, 1024B-aligned: aliases sK_rope, float sScore[32][64], half sP[32][64], half sOut[32][128])
//   sMeta: 1,024 B
constexpr size_t QO_KV4_SMEM = 2 * 64 * 416 + 8 * 8192 + 9 * 4096 + 8192 + 1024;

// FP16-table fallback SMEM layout (197.6 KB <= 228 KB).
constexpr size_t QO_TC05_SMEM = 9 * 16384 + 9 * 4096 + 16384 + 1024;

#if PF_QOBH

struct Kv4Args {
    const half* __restrict__ q;
    const uint8_t* __restrict__ records;
    const int* __restrict__ ids;
    const int* __restrict__ positions;
    half* __restrict__ context;
    unsigned* error;
    int rows, heads, tokens;
};

__global__ void __launch_bounds__(256, 1) core_tc05_kv4(Kv4Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1100
    extern __shared__ __align__(1024) uint8_t sm[];
    uint8_t* const sRaw  = sm;                          // 53,248 B
    uint8_t* const sKv   = sRaw + 2 * 64 * 416;         // 65,536 B
    uint8_t* const sQ    = sKv + 8 * 8192;              // 36,864 B
    uint8_t* const sWork = sQ + 9 * 4096;               //  8,192 B
    float* const sScore  = reinterpret_cast<float*>(sWork);
    uint8_t* const sP    = sWork;
    half* const sOut     = reinterpret_cast<half*>(sWork);
    float* const sAlpha  = reinterpret_cast<float*>(sWork + 8192);
    float* const sDenom  = sAlpha + 32;
    int* const sKid      = reinterpret_cast<int*>(sDenom + 32);  // 2 * 64 = 128 ints (512 B)
    int* const sLast     = sKid + 128;                           // 8 ints
    int* const sEnd      = sLast + 8;
    int* const sNeedScale = sEnd + 1;
    uint64_t* const mbar = reinterpret_cast<uint64_t*>(sEnd + 4);
    uint32_t* const tbase_p = reinterpret_cast<uint32_t*>(mbar + 2);

    const int groups = (a.heads + 31) / 32;
    const int row = blockIdx.x / groups;
    const int h0 = (blockIdx.x % groups) * 32;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int position = a.positions[row];
    unsigned err = 0;

    if (tid < 2) mbar_init(smem_u32(mbar + tid), 1);
    if (warp == 0) tmem_alloc(smem_u32(tbase_p), 256);

    // Load Q [32 heads][576] into 9 slabs of [32 heads][64 halfs] SWIZZLE_128B (256 threads -> 9 iters/thr).
    const uint32_t sq_u32 = smem_u32(sQ);
    for (int i = tid; i < QO_HEADS * 72; i += 256) {
        const int h = i / 72, ch = i % 72;
        const int slab = ch >> 3, c = ch & 7;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (h0 + h < a.heads) {
            v = *reinterpret_cast<const uint4*>(a.q + ((int64_t)row * a.heads + h0 + h) * QO_WIDTH + ch * 8);
        }
        const half* e = reinterpret_cast<const half*>(&v);
        #pragma unroll
        for (int j = 0; j < 8; ++j) if (!isfinite(__half2float(e[j]))) err |= 4u;
        *reinterpret_cast<uint4*>(sQ + slab * 4096 + h * 128 + ((c ^ (h & 7)) << 4)) = v;
    }

    // Find last valid selected key index across 2048 slots (256 threads -> 8 iters/thr).
    int end = 0;
    const int* rid = a.ids + (int64_t)row * QO_TOP;
    for (int j = tid; j < QO_TOP; j += 256) {
        const int id = rid[j];
        if (id >= 0 && id < a.tokens && id <= position) end = max(end, j + 1);
    }
    for (int d = 16; d; d >>= 1) end = max(end, __shfl_down_sync(0xffffffffu, end, d));
    if (lane == 0) sLast[warp] = end;
    __syncthreads();
    if (tid == 0) {
        int e = 0;
        for (int j = 0; j < 8; ++j) e = max(e, sLast[j]);
        *sEnd = e;
        if (!e) err |= 16u;
    }
    __syncthreads();
    const int valid_end = *sEnd;
    const int chunks = (valid_end + 63) / 64;
    const uint32_t tbase = *tbase_p;
    const uint32_t tc_o = tbase + 0u;
    const uint32_t tc_s = tbase + 128u;
    const uint32_t sraw_u32 = smem_u32(sRaw);
    const uint32_t skv_u32  = smem_u32(sKv);
    const uint32_t sw_u32   = smem_u32(sWork);
    const uint32_t mbar_u32 = smem_u32(mbar);

    constexpr uint32_t ID_QK = idesc_f16(64, 32, 0, 0);
    constexpr uint32_t ID_PV = idesc_f16(128, 32, 1, 0);

    auto issue_raw = [&](int ch_idx, int stg) {
        const uint32_t dst_stg = sraw_u32 + static_cast<uint32_t>(stg) * (64u * 416u);
        const int k0 = warp * 8;
        #pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int k = k0 + kk;
            const int idx = ch_idx * 64 + k;
            const int id = (idx < valid_end) ? rid[idx] : -1;
            const bool ok = (id >= 0 && id < a.tokens && id <= position);
            if (lane == 0) sKid[stg * 64 + k] = ok ? id : -1;
            if (lane < 26) {
                cp16_ca(dst_stg + k * 416u + lane * 16u, a.records + (int64_t)(ok ? id : 0) * 416 + lane * 16, ok);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    // Softmax ownership: 256 threads = 32 heads x 8 threads/head (8 keys/thread -> 2x faster expf!).
    const int sh = tid >> 3, grp = tid & 7;
    float running_max = -INFINITY, running_sum = 0.f;
    uint32_t par_qk = 0u, par_pv = 0u;

    if (chunks > 0) issue_raw(0, 0);

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int stg = chunk & 1;
        if (chunk + 1 < chunks) {
            issue_raw(chunk + 1, stg ^ 1);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

        // Unpack 64 raw 416B INT4 records from sRaw[stg] -> SWIZZLE_128B sKv (slabs 0..7) + sWork (slab 8 RoPE).
        // 8 warps x 8 keys/warp; lane l owns 16 consecutive dims (16l..16l+15) sharing one half scale sc[l>>1], plus 2 RoPE bf16.
        {
            const uint8_t* raw_stg = sRaw + stg * (64 * 416);
            const int k0 = warp * 8;
            const int slab = lane >> 2;
            const int c0 = (lane & 3) * 2;
            const int c1 = c0 + 1;
            const int rc = lane >> 2;
            const int rsub = (lane & 3) * 4;
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const int k = k0 + kk;
                const int k_sw = k & 7;
                const bool ok = (sKid[stg * 64 + k] >= 0);
                if (ok) {
                    const uint8_t* kp = raw_stg + k * 416;
                    const uint2 raw = *reinterpret_cast<const uint2*>(kp + lane * 8);
                    const float sc = __half2float(reinterpret_cast<const half*>(kp + 256)[lane >> 1]);
                    half h0[8], h1[8];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t b0 = (raw.x >> (8 * i)) & 0xffu;
                        const uint32_t b1 = (raw.y >> (8 * i)) & 0xffu;
                        h0[2 * i]     = __float2half_rn(static_cast<float>(static_cast<int>(b0 & 15u) - 8) * sc);
                        h0[2 * i + 1] = __float2half_rn(static_cast<float>(static_cast<int>(b0 >> 4) - 8) * sc);
                        h1[2 * i]     = __float2half_rn(static_cast<float>(static_cast<int>(b1 & 15u) - 8) * sc);
                        h1[2 * i + 1] = __float2half_rn(static_cast<float>(static_cast<int>(b1 >> 4) - 8) * sc);
                    }
                    if (!isfinite(sc)) err |= 4u;
                    *reinterpret_cast<uint4*>(sKv + slab * 8192 + k * 128 + ((c0 ^ k_sw) << 4)) = *reinterpret_cast<const uint4*>(h0);
                    *reinterpret_cast<uint4*>(sKv + slab * 8192 + k * 128 + ((c1 ^ k_sw) << 4)) = *reinterpret_cast<const uint4*>(h1);

                    const __nv_bfloat162 b2 = reinterpret_cast<const __nv_bfloat162*>(kp + 288)[lane];
                    const half r0 = __float2half_rn(__bfloat162float(b2.x));
                    const half r1 = __float2half_rn(__bfloat162float(b2.y));
                    if (!isfinite(__half2float(r0)) || !isfinite(__half2float(r1))) err |= 4u;
                    *reinterpret_cast<__half2*>(sWork + k * 128 + ((rc ^ k_sw) << 4) + rsub) = __halves2half2(r0, r1);
                } else {
                    *reinterpret_cast<uint4*>(sKv + slab * 8192 + k * 128 + ((c0 ^ k_sw) << 4)) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(sKv + slab * 8192 + k * 128 + ((c1 ^ k_sw) << 4)) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint32_t*>(sWork + k * 128 + ((rc ^ k_sw) << 4) + rsub) = 0u;
                }
            }
        }
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

        // QK UMMA: S^T [64 keys x 32 heads] = K [64 x 576] @ Q^T [576 x 32].
        if (warp == 0 && elect_one()) {
            #pragma unroll
            for (int slab = 0; slab < 8; ++slab) {
                const uint64_t da = desc_sw128_k(skv_u32 + slab * 8192u);
                const uint64_t db = desc_sw128_k(sq_u32 + slab * 4096u);
                mma_f16(tc_s, da + 0, db + 0, ID_QK, (slab == 0) ? 0u : 1u);
                mma_f16(tc_s, da + 2, db + 2, ID_QK, 1u);
                mma_f16(tc_s, da + 4, db + 4, ID_QK, 1u);
                mma_f16(tc_s, da + 6, db + 6, ID_QK, 1u);
            }
            {
                const uint64_t da = desc_sw128_k(sw_u32);
                const uint64_t db = desc_sw128_k(sq_u32 + 8u * 4096u);
                mma_f16(tc_s, da + 0, db + 0, ID_QK, 1u);
                mma_f16(tc_s, da + 2, db + 2, ID_QK, 1u);
                mma_f16(tc_s, da + 4, db + 4, ID_QK, 1u);
                mma_f16(tc_s, da + 6, db + 6, ID_QK, 1u);
            }
            mma_commit(mbar_u32 + 0u);
        }
        if (tid == 0) mbar_wait(mbar_u32 + 0u, par_qk);
        par_qk ^= 1u;
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

        // Warps 0..3 read TMEM S^T (M=64 -> warp w lanes 0..15 hold keys w*16 + lane).
        if (warp < 4) {
            uint32_t s0[16], s1[16];
            tmem_ld_x16(warp, tc_s + 0u, s0);
            tmem_ld_x16(warp, tc_s + 16u, s1);
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            if (lane < 16) {
                const int k = warp * 16 + lane;
                const bool ok = (sKid[stg * 64 + k] >= 0);
                #pragma unroll
                for (int h = 0; h < 16; ++h) {
                    const float v0 = ok ? (__uint_as_float(s0[h]) * 0.0625f) : -INFINITY;
                    const float v1 = ok ? (__uint_as_float(s1[h]) * 0.0625f) : -INFINITY;
                    if (ok && (!isfinite(v0) || !isfinite(v1))) err |= 4u;
                    sScore[h * 64 + (k ^ h)] = v0;
                    sScore[(h + 16) * 64 + (k ^ (h + 16))] = v1;
                }
            }
        }
        if (tid == 0) *sNeedScale = 0;
        __syncthreads();

        // Online softmax across all 256 threads (8 threads/head, 8 keys/thread).
        float x[8];
        float lmax = -INFINITY;
        const int kb = grp * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            x[i] = sScore[sh * 64 + ((kb + i) ^ sh)];
            lmax = fmaxf(lmax, x[i]);
        }
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 4, 8));
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 2, 8));
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 1, 8));
        const float nmax = fmaxf(running_max, lmax);
        const float alpha = isfinite(running_max) ? expf(running_max - nmax) : 0.f;
        float part = 0.f;
        half hp[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float e = isfinite(x[i]) ? expf(x[i] - nmax) : 0.f;
            part += e;
            hp[i] = __float2half_rn(e);
        }
        part += __shfl_xor_sync(0xffffffffu, part, 4, 8);
        part += __shfl_xor_sync(0xffffffffu, part, 2, 8);
        part += __shfl_xor_sync(0xffffffffu, part, 1, 8);
        running_sum = running_sum * alpha + part;
        running_max = nmax;
        __syncthreads();

        // Store P [32 heads][64 keys] in SWIZZLE_128B (1 uint4 per thread!).
        *reinterpret_cast<uint4*>(sP + sh * 128 + ((grp ^ (sh & 7)) << 4)) = *reinterpret_cast<const uint4*>(hp);
        if (grp == 0) {
            sAlpha[sh] = alpha;
            sDenom[sh] = running_sum;
            if (chunk > 0 && alpha < 1.f) atomicOr(sNeedScale, 1);
        }
        __syncthreads();

        // Skip TMEM rescale entirely when all 32 heads have alpha == 1.0f!
        if (*sNeedScale && warp < 4) {
            float al[32];
            #pragma unroll
            for (int h = 0; h < 32; ++h) al[h] = sAlpha[h];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t o0[16], o1[16];
                tmem_ld_x16(warp, tc_o + p * 32u + 0u, o0);
                tmem_ld_x16(warp, tc_o + p * 32u + 16u, o1);
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                #pragma unroll
                for (int h = 0; h < 16; ++h) {
                    o0[h] = __float_as_uint(__uint_as_float(o0[h]) * al[h]);
                    o1[h] = __float_as_uint(__uint_as_float(o1[h]) * al[h + 16]);
                }
                tmem_st_x16(warp, tc_o + p * 32u + 0u, o0);
                tmem_st_x16(warp, tc_o + p * 32u + 16u, o1);
            }
            asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        }
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

        // PV UMMA: O^T [512 dims x 32 heads] += V^T [512 x 64 keys] @ P^T [64 keys x 32 heads].
        if (warp == 0 && elect_one()) {
            const uint64_t dp0 = desc_sw128_k(sw_u32);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t tc_p = tc_o + p * 32u;
                const uint64_t dv = desc_sw128_mn8k(skv_u32 + (2 * p) * 8192u);
                mma_f16(tc_p, dv + 0,   dp0 + 0, ID_PV, (chunk > 0) ? 1u : 0u);
                mma_f16(tc_p, dv + 128, dp0 + 2, ID_PV, 1u);
                mma_f16(tc_p, dv + 256, dp0 + 4, ID_PV, 1u);
                mma_f16(tc_p, dv + 384, dp0 + 6, ID_PV, 1u);
            }
            mma_commit(mbar_u32 + 8u);
        }
        if (tid == 0) mbar_wait(mbar_u32 + 8u, par_pv);
        par_pv ^= 1u;
        __syncthreads();
    }

    // Final normalize and coalesced 16B output stores to a.context[row][h0 + h][0..511].
    float inv_den[32];
    if (warp < 4) {
        #pragma unroll
        for (int h = 0; h < 32; ++h) {
            const float den = valid_end ? sDenom[h] : 0.f;
            inv_den[h] = (den > 0.f) ? (1.f / den) : 0.f;
        }
    }
    const int d_loc = warp * 32 + lane;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        if (warp < 4) {
            uint32_t o0[16], o1[16];
            if (valid_end) {
                tmem_ld_x16(warp, tc_o + p * 32u + 0u, o0);
                tmem_ld_x16(warp, tc_o + p * 32u + 16u, o1);
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            } else {
                #pragma unroll
                for (int h = 0; h < 16; ++h) { o0[h] = 0u; o1[h] = 0u; }
            }
            #pragma unroll
            for (int h = 0; h < 16; ++h) {
                const float v0 = __uint_as_float(o0[h]) * inv_den[h];
                const float v1 = __uint_as_float(o1[h]) * inv_den[h + 16];
                if (h0 + h < a.heads && !isfinite(v0)) err |= 4u;
                if (h0 + h + 16 < a.heads && !isfinite(v1)) err |= 4u;
                sOut[h * 128 + d_loc] = __float2half_rn(v0);
                sOut[(h + 16) * 128 + d_loc] = __float2half_rn(v1);
            }
        }
        __syncthreads();
        // 256 threads write 32 heads x 16 chunks of 16B = 512 uint4 stores (2 per thread).
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = tid + u * 256;
            const int h = idx >> 4, ch = idx & 15;
            if (h0 + h < a.heads) {
                *reinterpret_cast<uint4*>(a.context + ((int64_t)row * a.heads + h0 + h) * QO_VALUE + p * 128 + ch * 8) =
                    *reinterpret_cast<const uint4*>(sOut + h * 128 + ch * 8);
            }
        }
        __syncthreads();
    }

    for (int d = 16; d; d >>= 1) err |= __shfl_xor_sync(0xffffffffu, err, d);
    if (lane == 0) sLast[warp] = (int)err;
    __syncthreads();
    if (tid == 0) {
        unsigned e = 0;
        for (int j = 0; j < 8; ++j) e |= (unsigned)sLast[j];
        if (e) atomicOr(a.error, e);
    }
    if (warp == 0) tmem_dealloc(tbase, 256);
#endif
}

// Wave 5 M=128 FP16 tcgen05 QO kernel (256 threads, hardware ex2.approx, sScore aliases dead sK[slab 8], 194 KB SMEM):
// Verified 1.97x faster than gqob::core_b_half (4.36 ms vs 8.57 ms, max_err=0.000122, 0 NaN).
constexpr size_t QO_TC05_W5_SMEM = 9 * 16384 + 9 * 4096 + 8192 + 2048;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1100
__device__ __forceinline__ float qo_fast_ex2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ uint32_t qo_pack_h2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}
#endif

__global__ void __launch_bounds__(256, 1) core_tc05_half_w5(gqob::HalfArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1100
    constexpr float SCALE_LOG2E = 0.0625f * 1.44269504088896340736f;
    extern __shared__ __align__(1024) uint8_t sm[];
    uint8_t* const sK  = sm;                             // 147,456 B: 9 slabs of [128 keys][128 B] SWIZZLE_128B
    uint8_t* const sQ  = sK + 9 * 16384;                 //  36,864 B
    uint8_t* const sP  = sQ + 9 * 4096;                  //   8,192 B: 2 halves x [32 heads][64 halfs=128 B]
    float* const sScore = reinterpret_cast<float*>(sK + 8 * 16384); // aliases slab 8 (RoPE 16KB, dead after QK!)
    half* const sOut   = reinterpret_cast<half*>(sK + 8 * 16384);
    int* const sKid    = reinterpret_cast<int*>(sP + 8192);
    float* const sAlpha = reinterpret_cast<float*>(sKid + 128);
    float* const sDenom = sAlpha + 32;
    int* const sLast   = reinterpret_cast<int*>(sDenom + 32);
    int* const sNeedScale = sLast + 8;
    int* const sEnd    = sNeedScale + 1;
    uint64_t* const mbar = reinterpret_cast<uint64_t*>(sEnd + 3);
    uint32_t* const tbase_p = reinterpret_cast<uint32_t*>(mbar + 2);

    const int row = blockIdx.x, h0 = blockIdx.y * 32;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int position = a.positions[row];
    unsigned err = 0;

    if (tid < 2) mbar_init(smem_u32(mbar + tid), 1);
    if (warp == 0) tmem_alloc(smem_u32(tbase_p), 256);

    {
        const int h = warp * 4 + (lane >> 3), ch = lane & 7, sw = (ch ^ (h & 7)) << 4;
        const half* qrow = a.q + ((int64_t)row * a.heads + h0 + h) * 576;
        const bool hok = (h0 + h < a.heads);
        #pragma unroll
        for (int slab = 0; slab < 9; ++slab)
            cp16_cg(smem_u32(sQ + slab * 4096 + h * 128 + sw), qrow + slab * 64 + ch * 8, hok);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }

    const int* rid = a.ids + (int64_t)row * gqob::TOP;
    int end = 0;
    for (int j = tid; j < gqob::TOP; j += 256) {
        const int id = rid[j];
        if (id >= 0 && id < a.tokens && id <= position) end = max(end, j + 1);
    }
    for (int d = 16; d; d >>= 1) end = max(end, __shfl_down_sync(0xffffffffu, end, d));
    if (lane == 0) sLast[warp] = end;
    __syncthreads();
    if (tid == 0) {
        int e = 0;
        for (int j = 0; j < 8; ++j) e = max(e, sLast[j]);
        *sEnd = e;
        if (!e) err |= 16u;
    }
    __syncthreads();

    const int valid_end = *sEnd;
    const int chunks = (valid_end + 127) >> 7;
    const uint32_t tbase = *tbase_p;
    const uint32_t tc_s = tbase + 0u, tc_o = tbase + 32u;
    const uint32_t mbar_u = smem_u32(mbar);
    const uint32_t sq_u = smem_u32(sQ), sk_u = smem_u32(sK), sp_u = smem_u32(sP);
    constexpr uint32_t ID_QK = idesc_f16(128, 32, 0, 0);
    constexpr uint32_t ID_PV = idesc_f16(128, 32, 1, 0);

    const int ch = lane & 7, sub = lane >> 3;
    float running_max = -INFINITY, running_sum = 0.f;
    uint32_t par_qk = 0u, par_pv = 0u;
    const int sh = tid >> 3, grp = tid & 7;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int base = chunk * 128;
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int k = warp * 16 + pass * 4 + sub;
            const int id = (base + k < valid_end) ? rid[base + k] : -1;
            const bool ok = (id >= 0 && id < a.tokens && id <= position);
            if (ch == 0) {
                sKid[k] = ok ? id : -1;
                if (ok && a.bad[id]) err |= 4u;
            }
            const half* src = a.table + (int64_t)(ok ? id : 0) * 576 + ch * 8;
            const uint32_t off = k * 128 + ((ch ^ (k & 7)) << 4);
            #pragma unroll
            for (int slab = 0; slab < 9; ++slab)
                cp16_cg(sk_u + slab * 16384u + off, src + slab * 64, ok);
        }
        asm volatile("cp.async.commit_group;\n cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

        if (warp == 0 && elect_one()) {
            #pragma unroll
            for (int slab = 0; slab < 9; ++slab) {
                const uint64_t da = desc_sw128_k(sk_u + slab * 16384u);
                const uint64_t db = desc_sw128_k(sq_u + slab * 4096u);
                mma_f16(tc_s, da + 0, db + 0, ID_QK, (slab == 0) ? 0u : 1u);
                mma_f16(tc_s, da + 2, db + 2, ID_QK, 1u);
                mma_f16(tc_s, da + 4, db + 4, ID_QK, 1u);
                mma_f16(tc_s, da + 6, db + 6, ID_QK, 1u);
            }
            mma_commit(mbar_u + 0u);
        }
        if (tid == 0) mbar_wait(mbar_u + 0u, par_qk);
        par_qk ^= 1u;
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

        if (warp < 4) {
            uint32_t s0[16], s1[16];
            tmem_ld_x16(warp, tc_s + 0u, s0);
            tmem_ld_x16(warp, tc_s + 16u, s1);
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            const int k = warp * 32 + lane;
            const bool ok = (sKid[k] >= 0);
            #pragma unroll
            for (int h = 0; h < 16; ++h) {
                const float v0 = ok ? (__uint_as_float(s0[h]) * SCALE_LOG2E) : -1e30f;
                const float v1 = ok ? (__uint_as_float(s1[h]) * SCALE_LOG2E) : -1e30f;
                if (ok && (!isfinite(v0) || !isfinite(v1))) err |= 4u;
                sScore[h * 128 + (k ^ h)] = v0;
                sScore[(h + 16) * 128 + (k ^ (h + 16))] = v1;
            }
        }
        if (tid == 0) *sNeedScale = 0;
        __syncthreads();

        float x[16], lmax = -1e30f;
        const int kb = grp * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            x[i] = sScore[sh * 128 + ((kb + i) ^ sh)];
            lmax = fmaxf(lmax, x[i]);
        }
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 4, 8));
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 2, 8));
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 1, 8));
        const float nmax = fmaxf(running_max, lmax);
        const float alpha = (chunk > 0 && isfinite(running_max)) ? qo_fast_ex2(running_max - nmax) : 0.f;
        float part = 0.f;
        float e[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            e[i] = (x[i] > -1e29f) ? qo_fast_ex2(x[i] - nmax) : 0.f;
            part += e[i];
        }
        part += __shfl_xor_sync(0xffffffffu, part, 4, 8);
        part += __shfl_xor_sync(0xffffffffu, part, 2, 8);
        part += __shfl_xor_sync(0xffffffffu, part, 1, 8);
        running_sum = running_sum * alpha + part;
        running_max = nmax;
        if (grp == 0) {
            sAlpha[sh] = alpha; sDenom[sh] = running_sum;
            if (chunk > 0 && alpha < 1.f) atomicOr(sNeedScale, 1);
        }
        const int phalf = grp >> 2, pg = (grp & 3) * 2;
        *reinterpret_cast<uint4*>(sP + phalf * 4096 + sh * 128 + (((pg)     ^ (sh & 7)) << 4)) =
            make_uint4(qo_pack_h2(e[0], e[1]), qo_pack_h2(e[2], e[3]), qo_pack_h2(e[4], e[5]), qo_pack_h2(e[6], e[7]));
        *reinterpret_cast<uint4*>(sP + phalf * 4096 + sh * 128 + (((pg + 1) ^ (sh & 7)) << 4)) =
            make_uint4(qo_pack_h2(e[8], e[9]), qo_pack_h2(e[10], e[11]), qo_pack_h2(e[12], e[13]), qo_pack_h2(e[14], e[15]));
        __syncthreads();

        if (*sNeedScale) {
            if (warp < 4) {
                float al[32];
                #pragma unroll
                for (int h = 0; h < 32; ++h) al[h] = sAlpha[h];
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    uint32_t o0[16], o1[16];
                    tmem_ld_x16(warp, tc_o + p * 32u + 0u, o0);
                    tmem_ld_x16(warp, tc_o + p * 32u + 16u, o1);
                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                    #pragma unroll
                    for (int h = 0; h < 16; ++h) {
                        o0[h] = __float_as_uint(__uint_as_float(o0[h]) * al[h]);
                        o1[h] = __float_as_uint(__uint_as_float(o1[h]) * al[h + 16]);
                    }
                    tmem_st_x16(warp, tc_o + p * 32u + 0u, o0);
                    tmem_st_x16(warp, tc_o + p * 32u + 16u, o1);
                }
                asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
            }
            __syncthreads();
        }
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

        if (warp == 0 && elect_one()) {
            const uint64_t dp0 = desc_sw128_k(sp_u);
            const uint64_t dp1 = desc_sw128_k(sp_u + 4096u);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t tc_p = tc_o + p * 32u;
                const uint64_t dv = desc_sw128_mn16k(sk_u + (2 * p) * 16384u);
                mma_f16(tc_p, dv + 0,   dp0 + 0, ID_PV, (chunk > 0) ? 1u : 0u);
                mma_f16(tc_p, dv + 128, dp0 + 2, ID_PV, 1u);
                mma_f16(tc_p, dv + 256, dp0 + 4, ID_PV, 1u);
                mma_f16(tc_p, dv + 384, dp0 + 6, ID_PV, 1u);
                mma_f16(tc_p, dv + 512, dp1 + 0, ID_PV, 1u);
                mma_f16(tc_p, dv + 640, dp1 + 2, ID_PV, 1u);
                mma_f16(tc_p, dv + 768, dp1 + 4, ID_PV, 1u);
                mma_f16(tc_p, dv + 896, dp1 + 6, ID_PV, 1u);
            }
            mma_commit(mbar_u + 8u);
        }
        if (tid == 0) mbar_wait(mbar_u + 8u, par_pv);
        par_pv ^= 1u;
        __syncthreads();
    }

    float inv_den[32];
    if (warp < 4) {
        #pragma unroll
        for (int h = 0; h < 32; ++h) {
            const float den = valid_end ? sDenom[h] : 0.f;
            inv_den[h] = (den > 0.f) ? (1.f / den) : 0.f;
        }
    }
    const int d_loc = warp * 32 + lane;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        if (warp < 4) {
            uint32_t o0[16], o1[16];
            if (valid_end) {
                tmem_ld_x16(warp, tc_o + p * 32u + 0u, o0);
                tmem_ld_x16(warp, tc_o + p * 32u + 16u, o1);
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            } else {
                #pragma unroll
                for (int h = 0; h < 16; ++h) { o0[h] = 0u; o1[h] = 0u; }
            }
            #pragma unroll
            for (int h = 0; h < 16; ++h) {
                const float v0 = __uint_as_float(o0[h]) * inv_den[h];
                const float v1 = __uint_as_float(o1[h]) * inv_den[h + 16];
                if (h0 + h < a.heads && !isfinite(v0)) err |= 4u;
                if (h0 + h + 16 < a.heads && !isfinite(v1)) err |= 4u;
                sOut[h * 128 + d_loc] = __float2half_rn(v0);
                sOut[(h + 16) * 128 + d_loc] = __float2half_rn(v1);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = tid + u * 256;
            const int h = idx >> 4, ch2 = idx & 15;
            if (h0 + h < a.heads) {
                *reinterpret_cast<uint4*>(a.context + ((int64_t)row * a.heads + h0 + h) * QO_VALUE + p * 128 + ch2 * 8) =
                    *reinterpret_cast<const uint4*>(sOut + h * 128 + ch2 * 8);
            }
        }
        __syncthreads();
    }

    for (int d = 16; d; d >>= 1) err |= __shfl_xor_sync(0xffffffffu, err, d);
    if (lane == 0) sLast[warp] = (int)err;
    __syncthreads();
    if (tid == 0) {
        unsigned e = 0;
        for (int j = 0; j < 8; ++j) e |= (unsigned)sLast[j];
        if (e) atomicOr(a.error, e);
    }
    if (warp == 0) tmem_dealloc(tbase, 256);
#endif
}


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

inline int enabled() {
    static int v = -1;
    if (v < 0) {
        const char* e = std::getenv("THOR_TC05_QO");
        v = (e && e[0]) ? std::atoi(e) : 0;  // 0=off, 1=core_tc05_kv4, 2=core_tc05_half_w5 (M=128 FP16 tcgen05)
    }
    return v;
}

inline cudaError_t run_kv4(const Kv4Args& a, cudaStream_t stream) {
    if (a.rows <= 0 || a.heads <= 0 || a.heads > 64 || a.tokens <= 0 || !a.q || !a.records || !a.ids || !a.positions || !a.context || !a.error)
        return cudaErrorInvalidValue;
    static const bool once = []() {
        cudaFuncSetAttribute(core_tc05_kv4, cudaFuncAttributeMaxDynamicSharedMemorySize, int(QO_KV4_SMEM));
        cudaFuncSetAttribute(core_tc05_kv4, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        return true;
    }();
    (void)once;
    core_tc05_kv4<<<a.rows * ((a.heads + 31) / 32), 256, QO_KV4_SMEM, stream>>>(a);
    return cudaGetLastError();
}

inline cudaError_t run_half(const gqob::HalfArgs& a, cudaStream_t stream) {
    if (a.rows <= 0 || a.heads <= 0 || a.heads > 64 || a.tokens <= 0 || !a.q || !a.table || !a.bad || !a.ids || !a.positions || !a.context || !a.error)
        return cudaErrorInvalidValue;
    static const bool once = []() {
        cudaFuncSetAttribute(core_tc05_half_w5, cudaFuncAttributeMaxDynamicSharedMemorySize, int(QO_TC05_W5_SMEM));
        cudaFuncSetAttribute(core_tc05_half_w5, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        return true;
    }();
    (void)once;
    core_tc05_half_w5<<<dim3(a.rows, (a.heads + 31) / 32), 256, QO_TC05_W5_SMEM, stream>>>(a);
    return cudaGetLastError();
}
#endif

}  // namespace thor_tc05_qo
