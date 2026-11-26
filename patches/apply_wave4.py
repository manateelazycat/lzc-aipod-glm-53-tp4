#!/usr/bin/env python3
"""Apply Wave 4 Thor T5000 optimizations cleanly & idempotently to /home/nvidia/gr8_thor:
  1. Revert L2::evict_first -> L2::256B / ld_nc in tr3_wide.cuh & dtr_exact_opt.cuh (-2.2 ms/step decode!)
  2. Dense-Trellis 128-bit wide4 coalescing (THOR_DTR_WIDE4=1, bit-identical 0 ULP, -4.0 ms/step M=1..32!)
     across dtr.cuh, dec_dense_opt.cuh, dtr_exact_opt.cuh, bind_prefill.cuh, thor_tc05_mx8.cuh, qp.cuh, rank.cuh
  3. Wave 4 thor_tc05_wt.cuh (3-stage prefetched fc1t 1.57x + persistent GP_PER_CTA=6 fc2t 1.28x!)
  4. TMR credit_probe stall fix + runtime THOR_TMR_MTU (4096/8192) in thor_fabric_tmr_tp4.cpp
"""
from pathlib import Path
import shutil

ROOT = Path("/home/nvidia/gr8_thor")

def patch_file(rel: str, repls: list[tuple[str, str]]):
    p = ROOT / rel
    txt = p.read_text()
    orig = txt
    for old, new in repls:
        if new in txt and old not in txt:
            continue  # already applied
        if old not in txt:
            raise RuntimeError(f"Target not found in {rel}:\n{old[:200]}")
        assert txt.count(old) == 1, f"Target not unique ({txt.count(old)}x) in {rel}"
        txt = txt.replace(old, new)
    if txt != orig:
        p.write_text(txt)
        print(f"[PATCHED] {rel}")
    else:
        print(f"[OK/SKIP] {rel}")

# 1. Revert L2::evict_first in tr3_wide.cuh
patch_file("engine/kernels/tr3_wide.cuh", [
(
"""__device__ __forceinline__ uint4 tr4w_ld128_p256(const void* p)
{
    uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1100
    asm volatile(
        "{\\n\\t.reg .b64 pol;\\n\\t"
        "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\\n\\t"
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], pol;\\n\\t}"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#else
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#endif
    return v;
}""",
"""__device__ __forceinline__ uint4 tr4w_ld128_p256(const void* p)
{
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}"""
),
])

# 2a. dtr.cuh: add wide4 field to Mat & Args, add wide4_enabled() + k_dtr_widen4 + widen_k4(), support wide4 in k_dtr & make_out
patch_file("engine/kernels/dtr.cuh", [
(
"""    int ldy = 0, odt = O_F16, nb_fast = 1;
    const __half* suh_d = nullptr;    // EPI_GLU: down's input-side vector [N]""",
"""    int ldy = 0, odt = O_F16, nb_fast = 1, wide4 = 0;
    const __half* suh_d = nullptr;    // EPI_GLU: down's input-side vector [N]"""
),
(
"""    const uint8_t* wb = a.w[mat] + nb * a.sB + j * TB;
    const uint8_t* gb = wb + g0 * a.sG;
    Tr3Lane<BITS, true> ld;
    ld.init(lane);
    // the first 8-tile group is requested before the prologue, so its DRAM latency overlaps it
    u32 na[DTR_UNR];
    #pragma unroll
    for (int u = 0; u < DTR_UNR; ++u) na[u] = ld.loadw(gb + u * (8 * TB), lane);""",
"""    const uint8_t* wb = a.w[mat] + nb * a.sB + (a.wide4 ? j * 1024 : j * TB);
    const uint8_t* gb = wb + g0 * a.sG;
    Tr3Lane<BITS, true> ld;
    ld.init(lane);
    // the first 8-tile group is requested before the prologue, so its DRAM latency overlaps it
    u32 na[DTR_UNR];
    if (a.wide4)
    {
        const uint4 w0 = tr4w_ld128_p256(gb + lane * 16);
        const uint4 w1 = tr4w_ld128_p256(gb + 512 + lane * 16);
        na[0] = w0.x; na[1] = w0.y; na[2] = w0.z; na[3] = w0.w;
        na[4] = w1.x; na[5] = w1.y; na[6] = w1.z; na[7] = w1.w;
    }
    else
    {
        #pragma unroll
        for (int u = 0; u < DTR_UNR; ++u) na[u] = ld.loadw(gb + u * (8 * TB), lane);
    }"""
),
(
"""            if (g + 1 < ng)
            {
                gb += a.sG;
                #pragma unroll
                for (int u = 0; u < DTR_UNR; ++u) na[u] = ld.loadw(gb + u * (8 * TB), lane);
            }""",
"""            if (g + 1 < ng)
            {
                gb += a.sG;
                if (a.wide4)
                {
                    const uint4 w0 = tr4w_ld128_p256(gb + lane * 16);
                    const uint4 w1 = tr4w_ld128_p256(gb + 512 + lane * 16);
                    na[0] = w0.x; na[1] = w0.y; na[2] = w0.z; na[3] = w0.w;
                    na[4] = w1.x; na[5] = w1.y; na[6] = w1.z; na[7] = w1.w;
                }
                else
                {
                    #pragma unroll
                    for (int u = 0; u < DTR_UNR; ++u) na[u] = ld.loadw(gb + u * (8 * TB), lane);
                }
            }"""
),
(
"""struct Mat
{
    const uint8_t* w = nullptr;
    const __half *suh = nullptr, *svh = nullptr;
    int K = 0, N = 0, side = 0;
    long long sB = 0, sG = 0;
    long long bytes() const { return static_cast<long long>(K) * N / 2; }    // K4
};""",
"""struct Mat
{
    const uint8_t* w = nullptr;
    const __half *suh = nullptr, *svh = nullptr;
    int K = 0, N = 0, side = 0, wide4 = 0;
    long long sB = 0, sG = 0;
    long long bytes() const { return static_cast<long long>(K) * N / 2; }    // K4
};

inline bool wide4_enabled()
{
    static int v = -1;
    if (v < 0)
    {
        const char* e = std::getenv("THOR_DTR_WIDE4");
        v = (e && e[0] == '1') ? 1 : 0;
    }
    return v != 0;
}

__global__ void __launch_bounds__(256) k_dtr_widen4(uint8_t* base)
{
    uint8_t* blk = base + static_cast<size_t>(blockIdx.x) * 8192;
    const int j = threadIdx.x >> 5, lane = threadIdx.x & 31;
    u32 w[8];
    #pragma unroll
    for (int u = 0; u < 8; ++u)
        w[u] = *reinterpret_cast<const u32*>(blk + (u * 8 + j) * 128 + lane * 4);
    __syncthreads();
    *reinterpret_cast<uint4*>(blk + j * 1024 + lane * 16) = make_uint4(w[0], w[1], w[2], w[3]);
    *reinterpret_cast<uint4*>(blk + j * 1024 + 512 + lane * 16) = make_uint4(w[4], w[5], w[6], w[7]);
}

inline void widen_k4(Mat& m, cudaStream_t st)
{
    if (!m.w || m.wide4) return;
    const long long nblk = m.bytes() / 8192;
    if (nblk <= 0 || (m.bytes() % 8192) != 0) return;
    k_dtr_widen4<<<static_cast<unsigned>(nblk), 256, 0, st>>>(const_cast<uint8_t*>(m.w));
    m.wide4 = 1;
}"""
),
(
"""    a.w[0] = m.w; a.sB = m.sB; a.sG = m.sG; a.K = m.K; a.N = m.N;""",
"""    a.w[0] = m.w; a.sB = m.sB; a.sG = m.sG; a.K = m.K; a.N = m.N; a.wide4 = m.wide4;"""
),
])

# 2b. dec_dense_opt.cuh: add int wide4 = 0 to DtrG
patch_file("engine/kernels/dec_dense_opt.cuh", [
(
"""    int K = 0, N = 0, ks = 1, M = 0;""",
"""    int K = 0, N = 0, ks = 1, M = 0, wide4 = 0;"""
),
])

# 2c. dtr_exact_opt.cuh: revert dtr_ldw_ef -> ld_nc AND add wide4 128-bit coalesced L2::256B loads!
patch_file("engine/kernels/dtr_exact_opt.cuh", [
(
"""__device__ __forceinline__ u32 dtr_ldw_ef(const uint8_t* tile, int lane)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1100
    u32 v;
    asm volatile(
        "{\\n\\t.reg .b64 pol;\\n\\t"
        "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\\n\\t"
        "ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], pol;\\n\\t}"
        : "=r"(v) : "l"(tile + lane * 4));
    return v;
#else
    return ld_nc(tile + lane * 4);
#endif
}

// Cooperative smem-staged xa loop with 4-tile double-buffered weight prefetch (exact sequential MMA order).
template <int NT>
__device__ __forceinline__ void run_groups_xsmem_u4(const Tr3Lane<dtr::BITS, true>& ld,
                                                    const uint8_t* gb, long long sG,
                                                    const u32* xa_base, int s0_grp, int xts,
                                                    int ng, int j, int lane,
                                                    uint2* sm_xq,
                                                    float (&acc)[NT][4])
{
    constexpr int TB = 32 * dtr::BITS;
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;

    u32 na[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) na[u] = dtr_ldw_ef(gb + u * (8 * TB), lane);

    for (int g = 0; g < ng; ++g)
    {
        const int sg = s0_grp + g * 8;
        #pragma unroll
        for (int t = 0; t < NT; ++t)
            sm_xq[t * 256 + j * 32 + lane] = __ldg(reinterpret_cast<const uint2*>(
                xa_base + static_cast<size_t>(t) * xts + static_cast<size_t>(sg + j) * 64 + lane * 2));
        __syncthreads();

        u32 wa[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) wa[u] = na[u];
        const uint8_t* gb_hi = gb + 4 * 8 * TB;
        #pragma unroll
        for (int u = 0; u < 4; ++u) na[u] = dtr_ldw_ef(gb_hi + u * (8 * TB), lane);
        #pragma unroll
        for (int u = 0; u < 4; ++u)
        {
            u32 f0[2], f1[2];
            ld.decodew(wa[u], f0, f1);
            #pragma unroll
            for (int t = 0; t < NT; ++t)
            {
                const uint2 b = sm_xq[t * 256 + u * 32 + lane];
                mma16816(acc[t], f0[0], f1[0], f0[1], f1[1], b.x, b.y);
            }
        }

        #pragma unroll
        for (int u = 0; u < 4; ++u) wa[u] = na[u];
        if (g + 1 < ng)
        {
            gb += sG;
            #pragma unroll
            for (int u = 0; u < 4; ++u) na[u] = dtr_ldw_ef(gb + u * (8 * TB), lane);
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u)
        {
            u32 f0[2], f1[2];
            ld.decodew(wa[u], f0, f1);
            #pragma unroll
            for (int t = 0; t < NT; ++t)
            {
                const uint2 b = sm_xq[t * 256 + (u + 4) * 32 + lane];
                mma16816(acc[t], f0[0], f1[0], f0[1], f1[1], b.x, b.y);
            }
        }
        __syncthreads();
    }
}

// Exact q_b group loop with 4-tile double-buffered weight prefetch across group boundaries.
template <int NT, int NG, class Emit>
__device__ __forceinline__ void run_qb_groups_u4(const Tr3Lane<dtr::BITS, true>& ld,
                                                 const uint8_t* gb, long long sG,
                                                 const u32* xb, int xts,
                                                 int lane, Emit&& emit)
{
    constexpr int TB = 32 * dtr::BITS;
    u32 na[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) na[u] = dtr_ldw_ef(gb + u * (8 * TB), lane);
    for (int g = 0; g < NG; ++g)
    {
        float gacc[NT][4];
        #pragma unroll
        for (int t = 0; t < NT; ++t) gacc[t][0] = gacc[t][1] = gacc[t][2] = gacc[t][3] = 0.f;

        u32 wa[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) wa[u] = na[u];
        const uint8_t* gb_hi = gb + 4 * 8 * TB;
        #pragma unroll
        for (int u = 0; u < 4; ++u) na[u] = dtr_ldw_ef(gb_hi + u * (8 * TB), lane);
        #pragma unroll
        for (int u = 0; u < 4; ++u)
        {
            u32 f0[2], f1[2];
            ld.decodew(wa[u], f0, f1);
            #pragma unroll
            for (int t = 0; t < NT; ++t)
            {
                const uint2 b = __ldg(reinterpret_cast<const uint2*>(xb + t * xts + u * 64));
                mma16816(gacc[t], f0[0], f1[0], f0[1], f1[1], b.x, b.y);
            }
        }

        #pragma unroll
        for (int u = 0; u < 4; ++u) wa[u] = na[u];
        if (g + 1 < NG)
        {
            gb += sG;
            #pragma unroll
            for (int u = 0; u < 4; ++u) na[u] = dtr_ldw_ef(gb + u * (8 * TB), lane);
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u)
        {
            u32 f0[2], f1[2];
            ld.decodew(wa[u], f0, f1);
            #pragma unroll
            for (int t = 0; t < NT; ++t)
            {
                const uint2 b = __ldg(reinterpret_cast<const uint2*>(xb + t * xts + (u + 4) * 64));
                mma16816(gacc[t], f0[0], f1[0], f0[1], f1[1], b.x, b.y);
            }
        }
        xb += 8 * 64;
        emit(g, gacc);
    }
}""",
"""__device__ __forceinline__ u32 dtr_ldw_ef(const uint8_t* tile, int lane)
{
    return ld_nc(tile + lane * 4);
}

// Cooperative smem-staged xa loop with 4-tile double-buffered weight prefetch (or 128-bit wide4 L2::256B!).
template <int NT>
__device__ __forceinline__ void run_groups_xsmem_u4(const Tr3Lane<dtr::BITS, true>& ld,
                                                    const uint8_t* gb, long long sG,
                                                    const u32* xa_base, int s0_grp, int xts,
                                                    int ng, int j, int lane,
                                                    uint2* sm_xq,
                                                    float (&acc)[NT][4], int wide4 = 0)
{
    constexpr int TB = 32 * dtr::BITS;
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;

    if (wide4)
    {
        uint4 nw0 = tr4w_ld128_p256(gb + lane * 16);
        uint4 nw1 = tr4w_ld128_p256(gb + 512 + lane * 16);
        for (int g = 0; g < ng; ++g)
        {
            const int sg = s0_grp + g * 8;
            #pragma unroll
            for (int t = 0; t < NT; ++t)
                sm_xq[t * 256 + j * 32 + lane] = __ldg(reinterpret_cast<const uint2*>(
                    xa_base + static_cast<size_t>(t) * xts + static_cast<size_t>(sg + j) * 64 + lane * 2));
            __syncthreads();

            const u32 wa[4] = {nw0.x, nw0.y, nw0.z, nw0.w};
            const u32 wb[4] = {nw1.x, nw1.y, nw1.z, nw1.w};
            if (g + 1 < ng)
            {
                gb += sG;
                nw0 = tr4w_ld128_p256(gb + lane * 16);
                nw1 = tr4w_ld128_p256(gb + 512 + lane * 16);
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u)
            {
                u32 f0[2], f1[2];
                ld.decodew(wa[u], f0, f1);
                #pragma unroll
                for (int t = 0; t < NT; ++t)
                {
                    const uint2 b = sm_xq[t * 256 + u * 32 + lane];
                    mma16816(acc[t], f0[0], f1[0], f0[1], f1[1], b.x, b.y);
                }
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u)
            {
                u32 f0[2], f1[2];
                ld.decodew(wb[u], f0, f1);
                #pragma unroll
                for (int t = 0; t < NT; ++t)
                {
                    const uint2 b = sm_xq[t * 256 + (u + 4) * 32 + lane];
                    mma16816(acc[t], f0[0], f1[0], f0[1], f1[1], b.x, b.y);
                }
            }
            __syncthreads();
        }
        return;
    }

    u32 na[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) na[u] = dtr_ldw_ef(gb + u * (8 * TB), lane);

    for (int g = 0; g < ng; ++g)
    {
        const int sg = s0_grp + g * 8;
        #pragma unroll
        for (int t = 0; t < NT; ++t)
            sm_xq[t * 256 + j * 32 + lane] = __ldg(reinterpret_cast<const uint2*>(
                xa_base + static_cast<size_t>(t) * xts + static_cast<size_t>(sg + j) * 64 + lane * 2));
        __syncthreads();

        u32 wa[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) wa[u] = na[u];
        const uint8_t* gb_hi = gb + 4 * 8 * TB;
        #pragma unroll
        for (int u = 0; u < 4; ++u) na[u] = dtr_ldw_ef(gb_hi + u * (8 * TB), lane);
        #pragma unroll
        for (int u = 0; u < 4; ++u)
        {
            u32 f0[2], f1[2];
            ld.decodew(wa[u], f0, f1);
            #pragma unroll
            for (int t = 0; t < NT; ++t)
            {
                const uint2 b = sm_xq[t * 256 + u * 32 + lane];
                mma16816(acc[t], f0[0], f1[0], f0[1], f1[1], b.x, b.y);
            }
        }

        #pragma unroll
        for (int u = 0; u < 4; ++u) wa[u] = na[u];
        if (g + 1 < ng)
        {
            gb += sG;
            #pragma unroll
            for (int u = 0; u < 4; ++u) na[u] = dtr_ldw_ef(gb + u * (8 * TB), lane);
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u)
        {
            u32 f0[2], f1[2];
            ld.decodew(wa[u], f0, f1);
            #pragma unroll
            for (int t = 0; t < NT; ++t)
            {
                const uint2 b = sm_xq[t * 256 + (u + 4) * 32 + lane];
                mma16816(acc[t], f0[0], f1[0], f0[1], f1[1], b.x, b.y);
            }
        }
        __syncthreads();
    }
}

// Exact q_b group loop with 4-tile double-buffered weight prefetch (or 128-bit wide4 L2::256B!).
template <int NT, int NG, class Emit>
__device__ __forceinline__ void run_qb_groups_u4(const Tr3Lane<dtr::BITS, true>& ld,
                                                 const uint8_t* gb, long long sG,
                                                 const u32* xb, int xts,
                                                 int lane, Emit&& emit, int wide4 = 0)
{
    constexpr int TB = 32 * dtr::BITS;
    if (wide4)
    {
        uint4 nw0 = tr4w_ld128_p256(gb + lane * 16);
        uint4 nw1 = tr4w_ld128_p256(gb + 512 + lane * 16);
        for (int g = 0; g < NG; ++g)
        {
            float gacc[NT][4];
            #pragma unroll
            for (int t = 0; t < NT; ++t) gacc[t][0] = gacc[t][1] = gacc[t][2] = gacc[t][3] = 0.f;
            const u32 wa[4] = {nw0.x, nw0.y, nw0.z, nw0.w};
            const u32 wb[4] = {nw1.x, nw1.y, nw1.z, nw1.w};
            if (g + 1 < NG)
            {
                gb += sG;
                nw0 = tr4w_ld128_p256(gb + lane * 16);
                nw1 = tr4w_ld128_p256(gb + 512 + lane * 16);
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u)
            {
                u32 f0[2], f1[2];
                ld.decodew(wa[u], f0, f1);
                #pragma unroll
                for (int t = 0; t < NT; ++t)
                {
                    const uint2 b = __ldg(reinterpret_cast<const uint2*>(xb + t * xts + u * 64));
                    mma16816(gacc[t], f0[0], f1[0], f0[1], f1[1], b.x, b.y);
                }
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u)
            {
                u32 f0[2], f1[2];
                ld.decodew(wb[u], f0, f1);
                #pragma unroll
                for (int t = 0; t < NT; ++t)
                {
                    const uint2 b = __ldg(reinterpret_cast<const uint2*>(xb + t * xts + (u + 4) * 64));
                    mma16816(gacc[t], f0[0], f1[0], f0[1], f1[1], b.x, b.y);
                }
            }
            xb += 8 * 64;
            emit(g, gacc);
        }
        return;
    }

    u32 na[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) na[u] = dtr_ldw_ef(gb + u * (8 * TB), lane);
    for (int g = 0; g < NG; ++g)
    {
        float gacc[NT][4];
        #pragma unroll
        for (int t = 0; t < NT; ++t) gacc[t][0] = gacc[t][1] = gacc[t][2] = gacc[t][3] = 0.f;

        u32 wa[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) wa[u] = na[u];
        const uint8_t* gb_hi = gb + 4 * 8 * TB;
        #pragma unroll
        for (int u = 0; u < 4; ++u) na[u] = dtr_ldw_ef(gb_hi + u * (8 * TB), lane);
        #pragma unroll
        for (int u = 0; u < 4; ++u)
        {
            u32 f0[2], f1[2];
            ld.decodew(wa[u], f0, f1);
            #pragma unroll
            for (int t = 0; t < NT; ++t)
            {
                const uint2 b = __ldg(reinterpret_cast<const uint2*>(xb + t * xts + u * 64));
                mma16816(gacc[t], f0[0], f1[0], f0[1], f1[1], b.x, b.y);
            }
        }

        #pragma unroll
        for (int u = 0; u < 4; ++u) wa[u] = na[u];
        if (g + 1 < NG)
        {
            gb += sG;
            #pragma unroll
            for (int u = 0; u < 4; ++u) na[u] = dtr_ldw_ef(gb + u * (8 * TB), lane);
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u)
        {
            u32 f0[2], f1[2];
            ld.decodew(wa[u], f0, f1);
            #pragma unroll
            for (int t = 0; t < NT; ++t)
            {
                const uint2 b = __ldg(reinterpret_cast<const uint2*>(xb + t * xts + (u + 4) * 64));
                mma16816(gacc[t], f0[0], f1[0], f0[1], f1[1], b.x, b.y);
            }
        }
        xb += 8 * 64;
        emit(g, gacc);
    }
}"""
),
# k_op_sub2_xsmem
(
"""    const uint8_t* w0 = a.w + nb * a.sB + j * TB;""",
"""    const uint8_t* w0 = a.w + nb * a.sB + (a.wide4 ? j * 1024 : j * TB);"""
),
(
"""        run_groups_xsmem_u4<NT>(ld, gb, a.sG, a.xa, s0, xts, ng, j, lane, sm_xq, gacc);""",
"""        run_groups_xsmem_u4<NT>(ld, gb, a.sG, a.xa, s0, xts, ng, j, lane, sm_xq, gacc, a.wide4);"""
),
# k_op_sub1_ks
(
"""    const int s0 = p * sp;
    const uint8_t* gb = a.w + nb * a.sB + j * TB + static_cast<long long>(s0 >> 3) * a.sG;""",
"""    const int s0 = p * sp;
    const uint8_t* gb = a.w + nb * a.sB + (a.wide4 ? j * 1024 : j * TB) + static_cast<long long>(s0 >> 3) * a.sG;"""
),
(
"""    run_groups_xsmem_u4<NT>(ld, gb, a.sG, a.xa, s0, xts, ng, j, lane, sm_xq, acc);""",
"""    run_groups_xsmem_u4<NT>(ld, gb, a.sG, a.xa, s0, xts, ng, j, lane, sm_xq, acc, a.wide4);"""
),
# k_qb_sub1_ks4
(
"""    const int g0 = p * NG;
    const uint8_t* gb = a.w + nb * a.sB + j * TB + static_cast<long long>(g0) * a.sG;
    const u32* xb = a.xa + static_cast<size_t>(g0 * 8) * 64 + lane * 2;
    Tr3Lane<dtr::BITS, true> ld;""",
"""    const int g0 = p * NG;
    const uint8_t* gb = a.w + nb * a.sB + (a.wide4 ? j * 1024 : j * TB) + static_cast<long long>(g0) * a.sG;
    const u32* xb = a.xa + static_cast<size_t>(g0 * 8) * 64 + lane * 2;
    Tr3Lane<dtr::BITS, true> ld;"""
),
# qb_ks2_sub2_body
(
"""    const int g0 = p * 8 + qq * 4;
    const uint8_t* gb = a.w + nb * a.sB + j * TB + static_cast<long long>(g0) * a.sG;""",
"""    const int g0 = p * 8 + qq * 4;
    const uint8_t* gb = a.w + nb * a.sB + (a.wide4 ? j * 1024 : j * TB) + static_cast<long long>(g0) * a.sG;"""
),
# run_qb_groups_u4 calls (pass a.wide4)
(
"""            store_acc_global<NT>(a.part + (static_cast<size_t>(nb) * NPARTS + slot_i) * M * 128, M, col, c, gacc);
        }
    });

    if (p == 0)""",
"""            store_acc_global<NT>(a.part + (static_cast<size_t>(nb) * NPARTS + slot_i) * M * 128, M, col, c, gacc);
        }
    }, a.wide4);

    if (p == 0)"""
),
(
"""        else
        {
            const int slot_i = 1 + (p - 1) * NG + g;
            store_acc_global<NT>(a.part + (static_cast<size_t>(nb) * NPARTS + slot_i) * M * 128, M, col, c, gacc);
        }
    });""",
"""        else
        {
            const int slot_i = 1 + (p - 1) * NG + g;
            store_acc_global<NT>(a.part + (static_cast<size_t>(nb) * NPARTS + slot_i) * M * 128, M, col, c, gacc);
        }
    }, a.wide4);"""
),
# make_qb_args + launch_o_proj: copy wide4!
(
"""    d.K = b.q_b_t.a.K; d.N = b.q_b_t.a.N; d.ks = ks; d.M = M;""",
"""    d.K = b.q_b_t.a.K; d.N = b.q_b_t.a.N; d.ks = ks; d.M = M; d.wide4 = b.q_b_t.a.wide4;"""
),
(
"""            d.K = b.o_proj_t.a.K; d.N = b.o_proj_t.a.N; d.ks = ks; d.M = M;""",
"""            d.K = b.o_proj_t.a.K; d.N = b.o_proj_t.a.N; d.ks = ks; d.M = M; d.wide4 = b.o_proj_t.a.wide4;"""
),
(
"""    d.K = b.o_proj_t.a.K; d.N = b.o_proj_t.a.N; d.ks = 1; d.M = M;""",
"""    d.K = b.o_proj_t.a.K; d.N = b.o_proj_t.a.N; d.ks = 1; d.M = M; d.wide4 = b.o_proj_t.a.wide4;"""
),
])

# 2d. bind_prefill.cuh: add tw_wide4 to Gemm & copy in make_gemm_tr
patch_file("engine/kernels/bind_prefill.cuh", [
(
"""    const uint8_t* tw = nullptr;
    long long tsB = 0, tsG = 0;""",
"""    const uint8_t* tw = nullptr;
    long long tsB = 0, tsG = 0;
    int tw_wide4 = 0;"""
),
(
"""    g.tw = m.w; g.tsB = m.sB; g.tsG = m.sG;""",
"""    g.tw = m.w; g.tsB = m.sB; g.tsG = m.sG; g.tw_wide4 = (m.wide4 || (dtr::wide4_enabled() && m.side == dtr::SIDE_IN && m.N == geom::HID)) ? 1 : 0;"""
),
])

# 2e. thor_tc05_mx8.cuh: support tw_wide4 in k_decode_tr4_to_e4 + always use 2-step decode-once when tw_wide4
patch_file("engine/kernels/thor_tc05_mx8.cuh", [
(
"""__global__ void __launch_bounds__(256, 4)
k_decode_tr4_to_e4(const uint8_t* __restrict__ tw, size_t tsB, size_t tsG, int K, uint8_t* __restrict__ out)
{
    const int bx = blockIdx.x, kt = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ uint8_t sB[128 * 128];

    Tr3Lane<4, false> tl;
    tl.init(lane);
    const int r8 = lane >> 2, kc = 2 * (lane & 3);
    const uint8_t* grp = tw + static_cast<size_t>(bx) * tsB + static_cast<size_t>(kt) * tsG;
    #pragma unroll
    for (int u = 0; u < 8; ++u)
    {
        const int ti = warp + u * 8, j = ti >> 3, c = ti & 7;
        const u32 raw = ld_nc(grp + ti * 128 + lane * 4);
        u32 f0[2], f1[2];
        tl.decodew(raw, f0, f1);
        const int n = c * 16 + r8, k = j * 16 + kc;
        *reinterpret_cast<uint16_t*>(sB + n * 128 + k)           = static_cast<uint16_t>(h2_e4m3x2_d(f0[0]));
        *reinterpret_cast<uint16_t*>(sB + n * 128 + k + 8)       = static_cast<uint16_t>(h2_e4m3x2_d(f0[1]));
        *reinterpret_cast<uint16_t*>(sB + (n + 8) * 128 + k)     = static_cast<uint16_t>(h2_e4m3x2_d(f1[0]));
        *reinterpret_cast<uint16_t*>(sB + (n + 8) * 128 + k + 8) = static_cast<uint16_t>(h2_e4m3x2_d(f1[1]));
    }""",
"""__global__ void __launch_bounds__(256, 4)
k_decode_tr4_to_e4(const uint8_t* __restrict__ tw, size_t tsB, size_t tsG, int K, uint8_t* __restrict__ out, int wide4 = 0)
{
    const int bx = blockIdx.x, kt = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ uint8_t sB[128 * 128];

    Tr3Lane<4, false> tl;
    tl.init(lane);
    const int r8 = lane >> 2, kc = 2 * (lane & 3);
    const uint8_t* grp = tw + static_cast<size_t>(bx) * tsB + static_cast<size_t>(kt) * tsG;
    if (wide4)
    {
        const uint4 cw0 = tr4w_ld128_p256(grp + warp * 1024 + lane * 16);
        const uint4 cw1 = tr4w_ld128_p256(grp + warp * 1024 + 512 + lane * 16);
        const u32 r8w[8] = {cw0.x, cw0.y, cw0.z, cw0.w, cw1.x, cw1.y, cw1.z, cw1.w};
        const int n = warp * 16 + r8;
        #pragma unroll
        for (int u = 0; u < 8; ++u)
        {
            u32 f0[2], f1[2];
            tl.decodew(r8w[u], f0, f1);
            const int k = u * 16 + kc;
            *reinterpret_cast<uint16_t*>(sB + n * 128 + k)           = static_cast<uint16_t>(h2_e4m3x2_d(f0[0]));
            *reinterpret_cast<uint16_t*>(sB + n * 128 + k + 8)       = static_cast<uint16_t>(h2_e4m3x2_d(f0[1]));
            *reinterpret_cast<uint16_t*>(sB + (n + 8) * 128 + k)     = static_cast<uint16_t>(h2_e4m3x2_d(f1[0]));
            *reinterpret_cast<uint16_t*>(sB + (n + 8) * 128 + k + 8) = static_cast<uint16_t>(h2_e4m3x2_d(f1[1]));
        }
    }
    else
    {
        #pragma unroll
        for (int u = 0; u < 8; ++u)
        {
            const int ti = warp + u * 8, j = ti >> 3, c = ti & 7;
            const u32 raw = ld_nc(grp + ti * 128 + lane * 4);
            u32 f0[2], f1[2];
            tl.decodew(raw, f0, f1);
            const int n = c * 16 + r8, k = j * 16 + kc;
            *reinterpret_cast<uint16_t*>(sB + n * 128 + k)           = static_cast<uint16_t>(h2_e4m3x2_d(f0[0]));
            *reinterpret_cast<uint16_t*>(sB + n * 128 + k + 8)       = static_cast<uint16_t>(h2_e4m3x2_d(f0[1]));
            *reinterpret_cast<uint16_t*>(sB + (n + 8) * 128 + k)     = static_cast<uint16_t>(h2_e4m3x2_d(f1[0]));
            *reinterpret_cast<uint16_t*>(sB + (n + 8) * 128 + k + 8) = static_cast<uint16_t>(h2_e4m3x2_d(f1[1]));
        }
    }"""
),
(
"""        if (g.M >= 512)
        {
            uint8_t* w8 = tr_e4_scratch(st, static_cast<size_t>(g.N) * g.K);
            if (w8)
            {
                k_decode_tr4_to_e4<<<dim3(g.N / 128, g.K / 128), 256, 0, st>>>(g.tw, g.tsB, g.tsG, g.K, w8);""",
"""        if (g.M >= 512 || g.tw_wide4)
        {
            uint8_t* w8 = tr_e4_scratch(st, static_cast<size_t>(g.N) * g.K);
            if (w8)
            {
                k_decode_tr4_to_e4<<<dim3(g.N / 128, g.K / 128), 256, 0, st>>>(g.tw, g.tsB, g.tsG, g.K, w8, g.tw_wide4);"""
),
])

# 2f. qp.cuh: set m.wide4 = dtr::wide4_enabled() in qp_oproj_gemm
patch_file("engine/runtime/qp.cuh", [
(
"""    m.K = 8192; m.N = HID; m.side = dtr::SIDE_IN;
    m.sB = 64 * 128; m.sG = qw::OT / 32;
    return bindp::make_gemm_tr(m, n, x8, y, 1, g);""",
"""    m.K = 8192; m.N = HID; m.side = dtr::SIDE_IN;
    m.sB = 64 * 128; m.sG = qw::OT / 32;
    m.wide4 = dtr::wide4_enabled() ? 1 : 0;
    return bindp::make_gemm_tr(m, n, x8, y, 1, g);"""
),
])

# 2g. rank.cuh: widen q_b and o_proj dense trellis in place when THOR_DTR_WIDE4=1
patch_file("engine/runtime/rank.cuh", [
(
"""            if (knob::tr3_wide4() && knob::pf_wt() && knob::v2_shared() != "trellis" && !knob::nowide2() &&
                y.T.t[bind::T_TR3_SG].p)
            {
                bind::widen_k4_fc1(y.T, st);
                bind::widen_k4_fc2(y.T, st);
            }""",
"""            if (knob::tr3_wide4() && knob::pf_wt() && knob::v2_shared() != "trellis" && !knob::nowide2() &&
                y.T.t[bind::T_TR3_SG].p)
            {
                bind::widen_k4_fc1(y.T, st);
                bind::widen_k4_fc2(y.T, st);
            }
            if (dtr::wide4_enabled())
            {
                dtr::widen_k4(y.T.mats.q_b, st);
                dtr::widen_k4(y.T.mats.o_proj, st);
            }"""
),
])

# 3. Copy upgraded Wave 4 thor_tc05_wt.cuh
src_wt = Path("/tmp/thor_tc05_wt_w4.cuh")
dst_wt = ROOT / "engine/kernels/thor_tc05_wt.cuh"
shutil.copy2(src_wt, dst_wt)
print(f"[COPIED] engine/kernels/thor_tc05_wt.cuh ({dst_wt.stat().st_size} bytes)")

# 4. thor_fabric_tmr_tp4.cpp: fix credit_probe stall loop + runtime THOR_TMR_MTU
patch_file("engine/comms/thor_fabric_tmr_tp4.cpp", [
(
"""    static constexpr uint32_t MAX_PEER_MULTI_PIPE = 4U;  // Total in-flight 128 KiB windows across ALL fabrics per peer
    static constexpr auto kAsyncRetransmitTimeout = std::chrono::microseconds(180);
    static constexpr auto kMultiRetransmitTimeout = std::chrono::microseconds(200);""",
"""    static constexpr uint32_t MAX_PEER_MULTI_PIPE = 4U;  // Total in-flight 128 KiB windows across ALL fabrics per peer
    static constexpr auto kAsyncRetransmitTimeout = std::chrono::microseconds(180);
    static constexpr auto kMultiRetransmitTimeout = std::chrono::microseconds(200);
    static inline uint32_t tx_mtu() {
        static uint32_t v = 0U;
        if (v == 0U) {
            const char* e = std::getenv("THOR_TMR_MTU");
            uint32_t req = (e && e[0]) ? uint32_t(std::atoi(e)) : TMR_MAX_PAYLOAD;
            if (req < 1024U) req = 1024U;
            if (req > TMR_MAX_PAYLOAD) req = TMR_MAX_PAYLOAD;
            req &= ~63U;
            v = req ? req : TMR_MAX_PAYLOAD;
        }
        return v;
    }"""
),
(
"""                        if (now - stall_t0 > std::chrono::microseconds(2000)) {
                            ps.credit_resync_cnt.fetch_add(1, std::memory_order_relaxed);
                            send_credit_probe(slot_idx, ps);
                            stall_t0 = now;
                        }""",
"""                        if (now - stall_t0 > std::chrono::microseconds(5000)) {
                            ps.credit_resync_cnt.fetch_add(1, std::memory_order_relaxed);
                            send_credit_probe(slot_idx, ps);
                            tx_drained = false;
                            stall_t0 = now;
                        }"""
),
(
"""            const size_t off = size_t(p) * TMR_MAX_PAYLOAD;
            const uint32_t clen = uint32_t(std::min<size_t>(TMR_MAX_PAYLOAD, op.bytes - off));""",
"""            const uint32_t mtu = tx_mtu();
            const size_t off = size_t(p) * mtu;
            const uint32_t clen = uint32_t(std::min<size_t>(mtu, op.bytes - off));"""
),
(
"""            if (op.bytes <= TMR_MAX_PAYLOAD && !op.sync_ack && !slot.xfer_active) {""",
"""            const uint32_t mtu = tx_mtu();
            if (op.bytes <= mtu && !op.sync_ack && !slot.xfer_active) {"""
),
(
"""            if (op.bytes <= TMR_MAX_PAYLOAD) {""",
"""            if (op.bytes <= mtu) {"""
),
(
"""            const uint32_t tot_chunks = uint32_t((op.bytes + TMR_MAX_PAYLOAD - 1U) / TMR_MAX_PAYLOAD);""",
"""            const uint32_t tot_chunks = uint32_t((op.bytes + mtu - 1U) / mtu);"""
),
])
print("ALL WAVE 4 PATCHES APPLIED SUCCESSFULLY!")
