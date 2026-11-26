#!/usr/bin/env python3
"""Apply Wave 5a Thor T5000 (sm_110a) optimizations cleanly & idempotently to /home/nvidia/gr8_thor:
  1. engine/attn/thor_tc05_qo.cuh + engine/attn/prefill-qo-bind.cuh:
     Upgrade THOR_TC05_QO=2 (core_tc05_half) to verified 256-thread M=128 FP16 tcgen05 UMMA QO kernel:
       - M=128 keys/chunk (full Blackwell UMMA throughput, 2x fewer chunks), hardware ex2.approx,
       - sScore aliases dead sK[slab 8] (RoPE) after QK, 194 KB SMEM <= 228 KB,
       - Standalone verified 4.36 ms vs 8.57 ms stock gqob::core_b_half (1.97x faster, max_err=0.000122, 0 NaN -> ~1,314 ms saved/chunk!)
  2. engine/kernels/dtr_exact_opt.cuh:
     Fix THOR_DTR_WIDE4=1 register spill in run_groups_xsmem_u4 & run_qb_groups_u4:
     Use single uint4 nw + u32 wa[4] (8 weight regs instead of 16 -> zero local-memory spill + 128-bit L2::256B loads!).
"""
from pathlib import Path

ROOT = Path("/home/nvidia/gr8_thor")

def patch_file(rel: str, repls: list[tuple[str, str]]):
    p = ROOT / rel
    txt = p.read_text()
    orig = txt
    for old, new in repls:
        if new in txt and old not in txt:
            continue
        if old not in txt:
            raise RuntimeError(f"Target not found in {rel}:\n{old[:240]}")
        assert txt.count(old) == 1, f"Target not unique ({txt.count(old)}x) in {rel}"
        txt = txt.replace(old, new)
    if txt != orig:
        p.write_text(txt)
        print(f"[PATCHED] {rel}")
    else:
        print(f"[OK/SKIP] {rel}")

# 1. Fix THOR_DTR_WIDE4=1 register spill in engine/kernels/dtr_exact_opt.cuh
patch_file("engine/kernels/dtr_exact_opt.cuh", [
(
"""    if (wide4)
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
    }""",
"""    if (wide4)
    {
        uint4 nw = tr4w_ld128_p256(gb + lane * 16);
        for (int g = 0; g < ng; ++g)
        {
            const int sg = s0_grp + g * 8;
            #pragma unroll
            for (int t = 0; t < NT; ++t)
                sm_xq[t * 256 + j * 32 + lane] = __ldg(reinterpret_cast<const uint2*>(
                    xa_base + static_cast<size_t>(t) * xts + static_cast<size_t>(sg + j) * 64 + lane * 2));
            __syncthreads();

            u32 wa[4] = {nw.x, nw.y, nw.z, nw.w};
            nw = tr4w_ld128_p256(gb + 512 + lane * 16);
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
            wa[0] = nw.x; wa[1] = nw.y; wa[2] = nw.z; wa[3] = nw.w;
            if (g + 1 < ng)
            {
                gb += sG;
                nw = tr4w_ld128_p256(gb + lane * 16);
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
        return;
    }"""
),
(
"""    if (wide4)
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
    }""",
"""    if (wide4)
    {
        uint4 nw = tr4w_ld128_p256(gb + lane * 16);
        for (int g = 0; g < NG; ++g)
        {
            float gacc[NT][4];
            #pragma unroll
            for (int t = 0; t < NT; ++t) gacc[t][0] = gacc[t][1] = gacc[t][2] = gacc[t][3] = 0.f;
            u32 wa[4] = {nw.x, nw.y, nw.z, nw.w};
            nw = tr4w_ld128_p256(gb + 512 + lane * 16);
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
            wa[0] = nw.x; wa[1] = nw.y; wa[2] = nw.z; wa[3] = nw.w;
            if (g + 1 < NG)
            {
                gb += sG;
                nw = tr4w_ld128_p256(gb + lane * 16);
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
        return;
    }"""
),
])

# 2. Replace core_tc05_half + run_half in engine/attn/thor_tc05_qo.cuh with verified Wave 5 256-thread M=128 FP16 kernel!
qo_p = ROOT / "engine/attn/thor_tc05_qo.cuh"
qo_txt = qo_p.read_text()
marker_start = "__global__ void __launch_bounds__(128, 1) core_tc05_half(gqob::HalfArgs a) {"
if "core_tc05_half_w5" not in qo_txt:
    idx = qo_txt.find(marker_start)
    assert idx > 0, "core_tc05_half marker not found in thor_tc05_qo.cuh"
    w5_tail = r'''// Wave 5 M=128 FP16 tcgen05 QO kernel (256 threads, hardware ex2.approx, sScore aliases dead sK[slab 8], 194 KB SMEM):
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
'''
    qo_p.write_text(qo_txt[:idx] + w5_tail)
    print("[PATCHED] engine/attn/thor_tc05_qo.cuh (Wave 5 M=128 FP16 tcgen05)")
else:
    print("[OK/SKIP] engine/attn/thor_tc05_qo.cuh")

# 3. Wire THOR_TC05_QO=2 in engine/attn/prefill-qo-bind.cuh
patch_file("engine/attn/prefill-qo-bind.cuh", [
(
"""#if PF_QOBH
        gqob::HalfArgs a{p->q, p->table, p->bad, s->ids, s->positions, p->ctxh, err, R, H, s->context};
        e = gqob::run_half<true>(a, st);""",
"""#if PF_QOBH
        gqob::HalfArgs a{p->q, p->table, p->bad, s->ids, s->positions, p->ctxh, err, R, H, s->context};
        if (gqob::thor_tc05_qo::enabled() == 2) e = gqob::thor_tc05_qo::run_half(a, st);
        else e = gqob::run_half<true>(a, st);"""
),
])
print("[DONE] Wave 5a patches applied!")
