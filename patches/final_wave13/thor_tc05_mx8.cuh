// Native Jetson AGX Thor Blackwell (sm_110a) 5th-Gen tcgen05 UMMA MXFP8 Prefill Dense GEMM.
// Drop-in accelerator for pf_dense_opt::try_launch (bind_prefill.cuh):
//   - Uses tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X (515 TFLOPS hardware peak, hardware UE8M0 scaling)
//   - Reads gr8's exact g.x8 528-byte MXFP8 records directly (0 changes to k_xq8/k_xq8_rot or scratch buffers)
//   - SWIZZLE_128B (K_tile = 128, full 128B DRAM/L2 cache line per row, 4 k32 MMAs per stage)
//   - Supports BN=128 and BN=256, CONST_S=true/false, F32/FP16/BF16 output, RS reduce-scatter output, g.osvh H128 epilogue, and g.w2 dual-GEMM
//   - Controlled by env THOR_TC05 (default 0 for clean baseline A/B; 1 = enable tcgen05 UMMA)
#pragma once

namespace thor_tc05
{

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1100
__device__ __forceinline__ uint32_t smem_u32(const void* p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp16_cg(uint32_t dst, const void* src, bool pred)
{
    if (pred) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
    else asm volatile("st.shared.v4.u32 [%0], {0,0,0,0};\n" :: "r"(dst) : "memory");
}
__device__ __forceinline__ uint64_t desc_sw128(uint32_t smem_ptr)
{
    return uint64_t((smem_ptr >> 4) & 0x3FFFu) | (1ull << 16) | (64ull << 32) | (1ull << 46) | (2ull << 61);
}
__device__ __forceinline__ uint32_t idesc_mxf8(int M, int N, int a_sf, int b_sf)
{
    return ((b_sf & 3u) << 4) | (((N >> 3) & 0x3Fu) << 17) | (1u << 23) | (((M >> 4) & 0x1Fu) << 24) | ((a_sf & 3u) << 29);
}
__device__ __forceinline__ void mbar_init(uint32_t m, uint32_t c = 1)
{
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(m), "r"(c) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t m, uint32_t par)
{
    asm volatile("{\n .reg .pred p;\n TC05_W:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 10000000;\n @!p bra TC05_W;\n}"
                 :: "r"(m), "r"(par) : "memory");
}
__device__ __forceinline__ void tmem_alloc(uint32_t dst, uint32_t ncols)
{
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(dst), "r"(ncols) : "memory");
}
__device__ __forceinline__ void tmem_dealloc(uint32_t tbase, uint32_t ncols)
{
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tbase), "r"(ncols) : "memory");
}
__device__ __forceinline__ void tmem_st_x4(uint32_t warp, uint32_t tcol, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3)
{
    asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1,%2,%3,%4};"
                 :: "r"(((32u * warp) << 16) | tcol), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void tmem_ld_x8(uint32_t warp, uint32_t tcol, uint32_t (&r)[8])
{
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
                 : "r"(((32u * warp) << 16) | tcol) : "memory");
}
__device__ __forceinline__ uint32_t elect_one()
{
    uint32_t ep;
    asm volatile("{\n .reg .pred p;\n elect.sync _|p, -1;\n selp.u32 %0, 1, 0, p;\n}" : "=r"(ep));
    return ep;
}
__device__ __forceinline__ void mma_mxf8(uint32_t tc, uint64_t da, uint64_t db, uint32_t idesc,
                                         uint32_t tsfa, uint32_t tsfb, uint32_t acc)
{
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %6, 0;\n"
                 "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X [%0], %1, %2, %3, [%4], [%5], p;\n}"
                 :: "r"(tc), "l"(da), "l"(db), "r"(idesc), "r"(tsfa), "r"(tsfb), "r"(acc) : "memory");
}
__device__ __forceinline__ void mma_commit(uint32_t m)
{
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(m) : "memory");
}
__device__ __forceinline__ uint32_t sw128_off(int r, int k)
{
    return uint32_t(r * 128 + (((k >> 4) ^ (r & 7)) << 4) + (k & 15));
}
#endif

template <int BN, int STAGES, bool RS, bool F32, bool CONST_S>
__global__ void __launch_bounds__(128, (BN == 128 ? 2 : 1))
k_gemm_mx8_tc05(Gemm g0, RsOut rs = RsOut())
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1100
    constexpr int BM = 128, BK = 128, NTH = 128, CP_AHEAD = STAGES - 2;
    constexpr int SA = BM * BK, SB = BN * BK, STG = SA + SB;
    constexpr int BCH = (BN * 8) / NTH;
    constexpr int NQ = BN / 32;
    constexpr uint32_t TMEM_COLS = (BN == 128) ? 256u : 512u;
    constexpr uint32_t SF_STRIDE = (BN == 128) ? 8u : 12u;

    Gemm g = g0;
    const bool rr = gridDim.y <= 8;
    const int lin = blockIdx.y * gridDim.x + blockIdx.x;
    int by = blockIdx.y, bx = blockIdx.x;
    if (rr)
    {
        by = lin % gridDim.y;
        bx = lin / gridDim.y;
    }
    else if (g0.rgrp > 1)
    {
        const int per = g0.rgrp * gridDim.x, grp = lin / per, gy0 = grp * g0.rgrp, gh = min(g0.rgrp, int(gridDim.y) - gy0);
        const int r = lin - grp * per;
        by = gy0 + r % gh;
        bx = r / gh;
    }
    if constexpr (!RS)
    {
        if (g0.w2)
        {
            const int nb1 = (g0.N + BN - 1) / BN;
            if (bx >= nb1)
            {
                bx -= nb1;
                g.w = g0.w2; g.ws = g0.ws2; g.N = g0.N2; g.y = g0.y2; g.ldy = g0.ldy2;
                g.bf16 = g0.bf162; g.osvh = g0.osvh2;
                if (g0.x8_2) g.x8 = g0.x8_2;
            }
        }
    }

    extern __shared__ __align__(1024) uint8_t sm[];
    const size_t ctrl_off = size_t(STAGES) * STG;
    uint64_t* mbar = reinterpret_cast<uint64_t*>(sm + ctrl_off);
    uint32_t* tbase_p = reinterpret_cast<uint32_t*>(mbar + STAGES);
    uint8_t* sfa_sm = reinterpret_cast<uint8_t*>(tbase_p + 4);  // [STAGES][512]

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int S = g.K / 32, KT = g.K / 128, RB = (g.M + 15) / 16;
    const int rb0 = by * 8, m0 = by * BM, c0 = bx * BN;

    if (tid < STAGES) mbar_init(smem_u32(mbar + tid), 1);
    if (warp == 0) tmem_alloc(smem_u32(tbase_p), TMEM_COLS);

    const uint8_t* bsrc[BCH];
    uint32_t bdst[BCH];
    bool bok[BCH];
    #pragma unroll
    for (int j = 0; j < BCH; ++j)
    {
        const int i = tid + j * NTH, r = i >> 3, c = i & 7;
        bok[j] = (c0 + r < g.N);
        bsrc[j] = g.w + size_t(bok[j] ? (c0 + r) : 0) * g.K + c * 16;
        bdst[j] = SA + r * 128 + ((c ^ (r & 7)) << 4);
    }

    const uint32_t* sfb_p[NQ];
    if constexpr (!CONST_S)
    {
        #pragma unroll
        for (int q = 0; q < NQ; ++q)
        {
            const int n = c0 + q * 32 + lane;
            sfb_p[q] = (n < g.N) ? reinterpret_cast<const uint32_t*>(g.ws + size_t(n) * S) : nullptr;
        }
    }

    const int rr_lo = lane >> 2, cc = lane & 3;
    const int k0 = warp * 32 + cc * 4, k1 = k0 + 16;
    uint32_t ax[8], ay[8], az[8], aw[8];
    #pragma unroll
    for (int rb_l = 0; rb_l < 8; ++rb_l)
    {
        const int r0 = rb_l * 16 + rr_lo, r1 = r0 + 8;
        ax[rb_l] = sw128_off(r0, k0);
        ay[rb_l] = sw128_off(r1, k0);
        az[rb_l] = sw128_off(r0, k1);
        aw[rb_l] = sw128_off(r1, k1);
    }

    const uint32_t s_base = smem_u32(sm);
    auto load_b = [&](int kt, int buf) {
        const uint32_t s0 = s_base + buf * STG;
        #pragma unroll
        for (int j = 0; j < BCH; ++j) cp16_cg(s0 + bdst[j], bsrc[j] + kt * 128, bok[j]);
    };
    auto load_a = [&](int kt, int buf) {
        uint8_t* a_buf = sm + buf * STG;
        uint8_t* sf_buf = sfa_sm + buf * 512;
        #pragma unroll
        for (int rb_l = 0; rb_l < 8; ++rb_l)
        {
            const int rb = rb0 + rb_l;
            uint4 v = make_uint4(0, 0, 0, 0);
            uint8_t sc = 127;
            if (rb < RB)
            {
                const uint8_t* rec = g.x8 + (size_t(rb) * S + kt * 4 + warp) * REC;
                v = __ldg(reinterpret_cast<const uint4*>(rec + lane * 16));
                if (lane < 16) sc = __ldg(rec + 512 + lane);
            }
            *reinterpret_cast<uint32_t*>(a_buf + ax[rb_l]) = v.x;
            *reinterpret_cast<uint32_t*>(a_buf + ay[rb_l]) = v.y;
            *reinterpret_cast<uint32_t*>(a_buf + az[rb_l]) = v.z;
            *reinterpret_cast<uint32_t*>(a_buf + aw[rb_l]) = v.w;
            if (lane < 16) sf_buf[(rb_l * 16 + lane) * 4 + warp] = sc;
        }
    };

    #pragma unroll
    for (int s = 0; s < CP_AHEAD; ++s)
    {
        if (s < KT) { load_b(s, s); load_a(s, s); }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }

    uint32_t sfb_n[NQ];
    if constexpr (!CONST_S)
    {
        #pragma unroll
        for (int q = 0; q < NQ; ++q) sfb_n[q] = sfb_p[q] ? __ldg(sfb_p[q]) : 0x7f7f7f7fu;
    }
    else
    {
        #pragma unroll
        for (int q = 0; q < NQ; ++q) sfb_n[q] = 0x7f7f7f7fu;
    }

    __syncthreads();
    const uint32_t tbase = *tbase_p, t_c = tbase;
    const uint32_t mbar_base = smem_u32(mbar);

    for (int kt = 0; kt < KT; ++kt)
    {
        const int buf = kt % STAGES;
        const uint32_t t_sfa = tbase + BN + buf * SF_STRIDE;
        const uint32_t t_sfb = t_sfa + 4;
        const uint32_t* sf32 = reinterpret_cast<const uint32_t*>(sfa_sm + buf * 512);
        tmem_st_x4(warp, t_sfa, sf32[lane], sf32[32 + lane], sf32[64 + lane], sf32[96 + lane]);
        tmem_st_x4(warp, t_sfb, sfb_n[0], sfb_n[1], sfb_n[2], sfb_n[3]);
        if constexpr (BN == 256) tmem_st_x4(warp, t_sfb + 4, sfb_n[4], sfb_n[5], sfb_n[6], sfb_n[7]);
        if constexpr (!CONST_S)
        {
            if (kt + 1 < KT)
            {
                #pragma unroll
                for (int q = 0; q < NQ; ++q) sfb_n[q] = sfb_p[q] ? __ldg(sfb_p[q] + kt + 1) : 0x7f7f7f7fu;
            }
        }
        asm volatile("cp.async.wait_group %0;\n" :: "n"(CP_AHEAD - 1) : "memory");
        if (kt >= 2 && tid == 0)
        {
            const int old = kt - 2;
            mbar_wait(mbar_base + (old % STAGES) * 8, (old / STAGES) & 1u);
        }
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

        if (warp == 0 && elect_one())
        {
            const uint32_t sa0 = s_base + buf * STG, sb0 = sa0 + SA;
            mma_mxf8(t_c, desc_sw128(sa0),      desc_sw128(sb0),      idesc_mxf8(128, BN, 0, 0), t_sfa, t_sfb, kt > 0 ? 1u : 0u);
            mma_mxf8(t_c, desc_sw128(sa0 + 32), desc_sw128(sb0 + 32), idesc_mxf8(128, BN, 1, 1), t_sfa, t_sfb, 1u);
            mma_mxf8(t_c, desc_sw128(sa0 + 64), desc_sw128(sb0 + 64), idesc_mxf8(128, BN, 2, 2), t_sfa, t_sfb, 1u);
            mma_mxf8(t_c, desc_sw128(sa0 + 96), desc_sw128(sb0 + 96), idesc_mxf8(128, BN, 3, 3), t_sfa, t_sfb, 1u);
            mma_commit(mbar_base + buf * 8);
        }
        const int nk = kt + CP_AHEAD;
        if (nk < KT) { load_b(nk, nk % STAGES); load_a(nk, nk % STAGES); }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }

    if (tid == 0)
    {
        for (int rem = max(0, KT - 2); rem < KT; ++rem)
            mbar_wait(mbar_base + (rem % STAGES) * 8, (rem / STAGES) & 1u);
    }
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    // Epilogue: optional H128 + svh output rotation (g.osvh) or direct store.
    // Reuse sm[] for the H128 rotation staging (128 rows x 128 cols x 2B fp16 = 32 KB << STAGES * STG).
    const int r_dp = 32 * warp + lane;
    const int row = m0 + r_dp;
    if (g.osvh)
    {
        constexpr int NBLK = BN / 128;
        #pragma unroll
        for (int blk = 0; blk < NBLK; ++blk)
        {
            const int cb = blk * 128;
            if (c0 + cb >= g.N) break;
            // Stage 128 rows x 128 cols as fp16 (matching gemm_rot_store: h = f16(acc), H128(h) * svh)
            __half* s16 = reinterpret_cast<__half*>(sm);
            constexpr int LD16 = 136;
            #pragma unroll
            for (int c = 0; c < 128; c += 8)
            {
                uint32_t v[8];
                tmem_ld_x8(warp, t_c + cb + c, v);
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                __half2 h0 = __floats2half2_rn(__uint_as_float(v[0]), __uint_as_float(v[1]));
                __half2 h1 = __floats2half2_rn(__uint_as_float(v[2]), __uint_as_float(v[3]));
                __half2 h2 = __floats2half2_rn(__uint_as_float(v[4]), __uint_as_float(v[5]));
                __half2 h3 = __floats2half2_rn(__uint_as_float(v[6]), __uint_as_float(v[7]));
                *reinterpret_cast<uint4*>(s16 + r_dp * LD16 + c) =
                    make_uint4(as_u32(h0), as_u32(h1), as_u32(h2), as_u32(h3));
            }
            __syncthreads();
            const uint2 sr = *reinterpret_cast<const uint2*>(g.osvh + c0 + cb + lane * 4);
            const float2 s01 = __half22float2(as_h2(sr.x)), s23 = __half22float2(as_h2(sr.y));
            for (int rr = warp; rr < 128; rr += 4)
            {
                const int rw = m0 + rr;
                if (rw >= g.M) break;
                const uint2 q = *reinterpret_cast<const uint2*>(s16 + rr * LD16 + lane * 4);
                const float2 f01 = __half22float2(as_h2(q.x)), f23 = __half22float2(as_h2(q.y));
                float v[4] = {f01.x, f01.y, f23.x, f23.y};
                had128(v, lane);
                v[0] = __fmul_rn(v[0], s01.x); v[1] = __fmul_rn(v[1], s01.y);
                v[2] = __fmul_rn(v[2], s23.x); v[3] = __fmul_rn(v[3], s23.y);
                const int col = c0 + cb + lane * 4;
                if constexpr (F32)
                    *reinterpret_cast<float4*>(static_cast<float*>(g.y) + size_t(rw) * g.ldy + col) = make_float4(v[0], v[1], v[2], v[3]);
                else if constexpr (RS)
                    *reinterpret_cast<uint2*>(rs_row(rs, rw, g.ldy) + col) = pack_o4(v, g.bf16);
                else
                    *reinterpret_cast<uint2*>(static_cast<uint16_t*>(g.y) + size_t(rw) * g.ldy + col) = pack_o4(v, g.bf16);
            }
            __syncthreads();
        }
        if (warp == 0) tmem_dealloc(tbase, TMEM_COLS);
        return;
    }

    #pragma unroll
    for (int c = 0; c < BN; c += 8)
    {
        uint32_t v[8];
        tmem_ld_x8(warp, t_c + c, v);
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
        if (row < g.M && c0 + c < g.N)
        {
            const int col = c0 + c;
            if constexpr (F32)
            {
                float* dst = static_cast<float*>(g.y) + size_t(row) * g.ldy + col;
                if (col + 8 <= g.N)
                {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(v[0], v[1], v[2], v[3]);
                    *reinterpret_cast<uint4*>(dst + 4) = make_uint4(v[4], v[5], v[6], v[7]);
                }
                else
                {
                    for (int i = 0; i < 8 && col + i < g.N; ++i) dst[i] = __uint_as_float(v[i]);
                }
            }
            else
            {
                uint16_t* dst = RS ? (rs_row(rs, row, g.ldy) + col) : (static_cast<uint16_t*>(g.y) + size_t(row) * g.ldy + col);
                const u32 p0 = pack_o2(__uint_as_float(v[0]), __uint_as_float(v[1]), g.bf16);
                const u32 p1 = pack_o2(__uint_as_float(v[2]), __uint_as_float(v[3]), g.bf16);
                const u32 p2 = pack_o2(__uint_as_float(v[4]), __uint_as_float(v[5]), g.bf16);
                const u32 p3 = pack_o2(__uint_as_float(v[6]), __uint_as_float(v[7]), g.bf16);
                if (col + 8 <= g.N)
                {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(p0, p1, p2, p3);
                }
                else
                {
                    const u32 ps[4] = {p0, p1, p2, p3};
                    for (int i = 0; i < 4 && col + 2 * i + 1 < g.N; ++i)
                        *reinterpret_cast<u32*>(dst + 2 * i) = ps[i];
                }
            }
        }
    }
    __syncthreads();
    if (warp == 0) tmem_dealloc(tbase, TMEM_COLS);
#endif
}

inline int tc05_enabled()
{
    static int v = -1;
    if (v < 0)
    {
        const char* e = std::getenv("THOR_TC05");
        v = (e && e[0] == '1') ? 1 : 0;
    }
    return v;
}

template <int BN, bool RS, bool F32, bool CONST_S>
inline void launch_tc05_cfg(const Gemm& g, const RsOut& rs, dim3 grid, cudaStream_t st)
{
    constexpr int ST = 4;
    constexpr size_t SMEM = size_t(ST) * (128 + BN) * 128 + ST * 8 + 16 + size_t(ST) * 512;
    static bool attr = false;
    if (!attr)
    {
        cudaFuncSetAttribute(k_gemm_mx8_tc05<BN, ST, RS, F32, CONST_S>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(SMEM));
        cudaFuncSetAttribute(k_gemm_mx8_tc05<BN, ST, RS, F32, CONST_S>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        attr = true;
    }
    k_gemm_mx8_tc05<BN, ST, RS, F32, CONST_S><<<grid, 128, SMEM, st>>>(g, rs);
}

// Fast 256-thread coalesced decode of dense trellis K4 (g.tw) -> [N][K] row-major E4M3 scratch (16 KB SMEM/CTA).
// Decodes o_proj ONCE (~0.15 ms) instead of 16x across M-tiles, then feeds k_gemm_mx8_tc05<256, CONST_S=true> (~0.55 ms)!
__global__ void __launch_bounds__(256, 4)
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
    }
    __syncthreads();
    // 256 threads write 128 rows x 128 B = 16 KB (4 coalesced uint4/thread!)
    const int row = tid >> 1, half = tid & 1;
    uint8_t* dst = out + static_cast<size_t>(bx * 128 + row) * K + kt * 128 + half * 64;
    const uint8_t* src = sB + row * 128 + half * 64;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        *reinterpret_cast<uint4*>(dst + i * 16) = *reinterpret_cast<const uint4*>(src + i * 16);
}

inline uint8_t* tr_e4_scratch(cudaStream_t st, size_t need)
{
    struct Slot { cudaStream_t st = nullptr; uint8_t* ptr = nullptr; size_t cap = 0; };
    static Slot slots[8];
    static volatile int lk = 0;
    while (__sync_lock_test_and_set(&lk, 1)) {}
    uint8_t* res = nullptr;
    for (int i = 0; i < 8; ++i)
    {
        if (slots[i].st == st && slots[i].ptr)
        {
            if (slots[i].cap >= need) { res = slots[i].ptr; break; }
            cudaStreamSynchronize(st);
            cudaFree(slots[i].ptr);
            slots[i].ptr = nullptr;
            slots[i].cap = 0;
            if (cudaMalloc(&slots[i].ptr, need) == cudaSuccess) { slots[i].cap = need; res = slots[i].ptr; }
            break;
        }
    }
    if (!res)
    {
        for (int i = 0; i < 8; ++i)
        {
            if (!slots[i].ptr)
            {
                if (cudaMalloc(&slots[i].ptr, need) == cudaSuccess)
                {
                    slots[i].st = st;
                    slots[i].cap = need;
                    res = slots[i].ptr;
                }
                break;
            }
        }
    }
    __sync_lock_release(&lk);
    return res;
}

inline int tc05_tr_enabled()
{
    static int v = -1;
    if (v < 0)
    {
        const char* e = std::getenv("THOR_TC05_TR");
        v = (e && e[0]) ? (e[0] == '1' ? 1 : 0) : tc05_enabled();
    }
    return v;
}

// Native Thor sm_110a tcgen05 UMMA for dense trellis K4 GEMMs (g.tw, e.g. prefill o_proj).
// 2-stage pipeline (65 KB SMEM, 256 TMEM cols -> 2-3 CTAs/SM): decodes 64 raw 16x16 K4 tiles (8 KB) directly into
// SWIZZLE_128B E4M3 sB and executes tcgen05.mma.kind::mxf8f6f4 with constant B scale = 127.
template <bool RS, bool F32>
__global__ void __launch_bounds__(128, 2)
k_gemm_tr_tc05(Gemm g, RsOut rs = RsOut())
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1100
    constexpr int BM = 128, BN = 128, STAGES = 2;
    constexpr int SA = BM * 128, SB = BN * 128, STG = SA + SB;
    constexpr uint32_t TMEM_COLS = 256u, SF_STRIDE = 8u;

    const int lin = blockIdx.y * gridDim.x + blockIdx.x;
    int by = blockIdx.y, bx = blockIdx.x;
    if (gridDim.y <= 8)
    {
        by = lin % gridDim.y;
        bx = lin / gridDim.y;
    }
    else if (g.rgrp > 1)
    {
        const int per = g.rgrp * gridDim.x, grp = lin / per, gy0 = grp * g.rgrp, gh = min(g.rgrp, int(gridDim.y) - gy0);
        const int r = lin - grp * per;
        by = gy0 + r % gh;
        bx = r / gh;
    }

    extern __shared__ __align__(1024) uint8_t sm[];
    const size_t ctrl_off = size_t(STAGES) * STG;
    uint64_t* mbar = reinterpret_cast<uint64_t*>(sm + ctrl_off);
    uint32_t* tbase_p = reinterpret_cast<uint32_t*>(mbar + STAGES);
    uint8_t* sfa_sm = reinterpret_cast<uint8_t*>(tbase_p + 4);  // [STAGES][512]

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int S = g.K / 32, KT = g.K / 128, RB = (g.M + 15) / 16;
    const int rb0 = by * 8, m0 = by * BM, c0 = bx * BN;

    if (tid < STAGES) mbar_init(smem_u32(mbar + tid), 1);
    if (warp == 0) tmem_alloc(smem_u32(tbase_p), TMEM_COLS);
    __syncthreads();

    const uint32_t tbase = *tbase_p, t_c = tbase;
    const uint32_t s_base = smem_u32(sm);
    const uint32_t mbar_base = smem_u32(mbar);

    const int rr_lo = lane >> 2, cc = lane & 3;
    const int k0_a = warp * 32 + cc * 4, k1_a = k0_a + 16;
    uint32_t ax[8], ay[8], az[8], aw[8];
    #pragma unroll
    for (int rb_l = 0; rb_l < 8; ++rb_l)
    {
        const int r0 = rb_l * 16 + rr_lo, r1 = r0 + 8;
        ax[rb_l] = sw128_off(r0, k0_a);
        ay[rb_l] = sw128_off(r1, k0_a);
        az[rb_l] = sw128_off(r0, k1_a);
        aw[rb_l] = sw128_off(r1, k1_a);
    }

    Tr3Lane<4, false> tl;
    tl.init(lane);
    const int r8 = lane >> 2, kc = 2 * (lane & 3);
    const uint8_t* const tw_bx = g.tw + static_cast<size_t>(bx) * g.tsB;

    auto load_a = [&](int kt, int buf) {
        uint8_t* a_buf = sm + buf * STG;
        uint8_t* sf_buf = sfa_sm + buf * 512;
        #pragma unroll
        for (int rb_l = 0; rb_l < 8; ++rb_l)
        {
            const int rb = rb0 + rb_l;
            uint4 v = make_uint4(0, 0, 0, 0);
            uint8_t sc = 127;
            if (rb < RB)
            {
                const uint8_t* rec = g.x8 + (size_t(rb) * S + kt * 4 + warp) * REC;
                v = __ldg(reinterpret_cast<const uint4*>(rec + lane * 16));
                if (lane < 16) sc = __ldg(rec + 512 + lane);
            }
            *reinterpret_cast<uint32_t*>(a_buf + ax[rb_l]) = v.x;
            *reinterpret_cast<uint32_t*>(a_buf + ay[rb_l]) = v.y;
            *reinterpret_cast<uint32_t*>(a_buf + az[rb_l]) = v.z;
            *reinterpret_cast<uint32_t*>(a_buf + aw[rb_l]) = v.w;
            if (lane < 16) sf_buf[(rb_l * 16 + lane) * 4 + warp] = sc;
        }
    };
    auto decode_b = [&](int kt, int buf) {
        uint8_t* b_buf = sm + buf * STG + SA;
        const uint8_t* grp = tw_bx + static_cast<size_t>(kt) * g.tsG;
        #pragma unroll
        for (int u = 0; u < 16; ++u)
        {
            const int ti = warp + u * 4, j = ti >> 3, c = ti & 7;
            const u32 raw = ld_nc(grp + ti * 128 + lane * 4);
            u32 f0[2], f1[2];
            tl.decodew(raw, f0, f1);
            const int n = c * 16 + r8, k = j * 16 + kc;
            *reinterpret_cast<uint16_t*>(b_buf + sw128_off(n, k))         = static_cast<uint16_t>(h2_e4m3x2_d(f0[0]));
            *reinterpret_cast<uint16_t*>(b_buf + sw128_off(n, k + 8))     = static_cast<uint16_t>(h2_e4m3x2_d(f0[1]));
            *reinterpret_cast<uint16_t*>(b_buf + sw128_off(n + 8, k))     = static_cast<uint16_t>(h2_e4m3x2_d(f1[0]));
            *reinterpret_cast<uint16_t*>(b_buf + sw128_off(n + 8, k + 8)) = static_cast<uint16_t>(h2_e4m3x2_d(f1[1]));
        }
    };

    uint32_t par[STAGES] = {0u, 0u};
    for (int kt = 0; kt < KT; ++kt)
    {
        const int buf = kt & 1;
        if (kt >= STAGES)
        {
            if (tid == 0) mbar_wait(mbar_base + buf * 8u, par[buf]);
            par[buf] ^= 1u;
            __syncthreads();
        }
        load_a(kt, buf);
        decode_b(kt, buf);
        __syncthreads();
        const uint32_t t_sfa = tbase + BN + buf * SF_STRIDE;
        const uint32_t t_sfb = t_sfa + 4;
        const uint32_t* sf32 = reinterpret_cast<const uint32_t*>(sfa_sm + buf * 512);
        tmem_st_x4(warp, t_sfa, sf32[lane], sf32[32 + lane], sf32[64 + lane], sf32[96 + lane]);
        tmem_st_x4(warp, t_sfb, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu);
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

        if (warp == 0 && elect_one())
        {
            const uint32_t sa0 = s_base + buf * STG, sb0 = sa0 + SA;
            mma_mxf8(t_c, desc_sw128(sa0),      desc_sw128(sb0),      idesc_mxf8(128, BN, 0, 0), t_sfa, t_sfb, kt > 0 ? 1u : 0u);
            mma_mxf8(t_c, desc_sw128(sa0 + 32), desc_sw128(sb0 + 32), idesc_mxf8(128, BN, 1, 1), t_sfa, t_sfb, 1u);
            mma_mxf8(t_c, desc_sw128(sa0 + 64), desc_sw128(sb0 + 64), idesc_mxf8(128, BN, 2, 2), t_sfa, t_sfb, 1u);
            mma_mxf8(t_c, desc_sw128(sa0 + 96), desc_sw128(sb0 + 96), idesc_mxf8(128, BN, 3, 3), t_sfa, t_sfb, 1u);
            mma_commit(mbar_base + buf * 8u);
        }
    }

    if (tid == 0)
    {
        for (int rem = max(0, KT - STAGES); rem < KT; ++rem)
            mbar_wait(mbar_base + (rem & 1) * 8u, par[rem & 1]);
    }
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    const int r_dp = 32 * warp + lane;
    const int row = m0 + r_dp;
    if (g.osvh)
    {
        __half* s16 = reinterpret_cast<__half*>(sm);
        constexpr int LD16 = 136;
        #pragma unroll
        for (int c = 0; c < 128; c += 8)
        {
            uint32_t v[8];
            tmem_ld_x8(warp, t_c + c, v);
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            __half2 h0 = __floats2half2_rn(__uint_as_float(v[0]), __uint_as_float(v[1]));
            __half2 h1 = __floats2half2_rn(__uint_as_float(v[2]), __uint_as_float(v[3]));
            __half2 h2 = __floats2half2_rn(__uint_as_float(v[4]), __uint_as_float(v[5]));
            __half2 h3 = __floats2half2_rn(__uint_as_float(v[6]), __uint_as_float(v[7]));
            *reinterpret_cast<uint4*>(s16 + r_dp * LD16 + c) =
                make_uint4(as_u32(h0), as_u32(h1), as_u32(h2), as_u32(h3));
        }
        __syncthreads();
        const uint2 sr = *reinterpret_cast<const uint2*>(g.osvh + c0 + lane * 4);
        const float2 s01 = __half22float2(as_h2(sr.x)), s23 = __half22float2(as_h2(sr.y));
        for (int rr = warp; rr < 128; rr += 4)
        {
            const int rw = m0 + rr;
            if (rw >= g.M) break;
            const uint2 q = *reinterpret_cast<const uint2*>(s16 + rr * LD16 + lane * 4);
            const float2 f01 = __half22float2(as_h2(q.x)), f23 = __half22float2(as_h2(q.y));
            float v[4] = {f01.x, f01.y, f23.x, f23.y};
            had128(v, lane);
            v[0] = __fmul_rn(v[0], s01.x); v[1] = __fmul_rn(v[1], s01.y);
            v[2] = __fmul_rn(v[2], s23.x); v[3] = __fmul_rn(v[3], s23.y);
            const int col = c0 + lane * 4;
            if constexpr (F32)
                *reinterpret_cast<float4*>(static_cast<float*>(g.y) + size_t(rw) * g.ldy + col) = make_float4(v[0], v[1], v[2], v[3]);
            else if constexpr (RS)
                *reinterpret_cast<uint2*>(rs_row(rs, rw, g.ldy) + col) = pack_o4(v, g.bf16);
            else
                *reinterpret_cast<uint2*>(static_cast<uint16_t*>(g.y) + size_t(rw) * g.ldy + col) = pack_o4(v, g.bf16);
        }
        __syncthreads();
        if (warp == 0) tmem_dealloc(tbase, TMEM_COLS);
        return;
    }

    #pragma unroll
    for (int c = 0; c < BN; c += 8)
    {
        uint32_t v[8];
        tmem_ld_x8(warp, t_c + c, v);
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
        if (row < g.M && c0 + c < g.N)
        {
            const int col = c0 + c;
            if constexpr (F32)
            {
                float* dst = static_cast<float*>(g.y) + size_t(row) * g.ldy + col;
                *reinterpret_cast<uint4*>(dst) = make_uint4(v[0], v[1], v[2], v[3]);
                *reinterpret_cast<uint4*>(dst + 4) = make_uint4(v[4], v[5], v[6], v[7]);
            }
            else
            {
                uint16_t* dst = RS ? (rs_row(rs, row, g.ldy) + col) : (static_cast<uint16_t*>(g.y) + size_t(row) * g.ldy + col);
                const u32 p0 = pack_o2(__uint_as_float(v[0]), __uint_as_float(v[1]), g.bf16);
                const u32 p1 = pack_o2(__uint_as_float(v[2]), __uint_as_float(v[3]), g.bf16);
                const u32 p2 = pack_o2(__uint_as_float(v[4]), __uint_as_float(v[5]), g.bf16);
                const u32 p3 = pack_o2(__uint_as_float(v[6]), __uint_as_float(v[7]), g.bf16);
                *reinterpret_cast<uint4*>(dst) = make_uint4(p0, p1, p2, p3);
            }
        }
    }
    __syncthreads();
    if (warp == 0) tmem_dealloc(tbase, TMEM_COLS);
#endif
}

template <bool RS, bool F32>
inline void launch_tr_tc05_cfg(const Gemm& g, const RsOut& rs, dim3 grid, cudaStream_t st)
{
    constexpr size_t SMEM = size_t(2) * (128 + 128) * 128 + 16 + 16 + size_t(2) * 512;
    static bool attr = false;
    if (!attr)
    {
        cudaFuncSetAttribute(k_gemm_tr_tc05<RS, F32>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(SMEM));
        attr = true;
    }
    k_gemm_tr_tc05<RS, F32><<<grid, 128, SMEM, st>>>(g, rs);
}

// Returns true if handled by Thor sm_110a tcgen05 UMMA.
inline bool try_launch(const Gemm& g, const RsOut& rs, bool big, int nsm, cudaStream_t st)
{
    if (!tc05_enabled() || (!big && !g.tw_wide4)) return false;
    if (g.tw)
    {
#if G6_MODEL_FLASH
        if (g.h16) return false;
#endif
        if (!tc05_tr_enabled() || g.w2 || (g.K & 127) != 0 || (g.N & 127) != 0) return false;
        const int RB = (g.M + 15) / 16;
        const int gy = (RB + 7) / 8;
        // For M >= 512 (gy >= 4), decode K4 -> E4M3 ONCE (~0.15 ms) and run 515 TFLOPS BN=256 MXFP8 UMMA (~0.55 ms)!
        if (g.M >= 512 || g.tw_wide4)
        {
            uint8_t* w8 = tr_e4_scratch(st, static_cast<size_t>(g.N) * g.K);
            if (w8)
            {
                k_decode_tr4_to_e4<<<dim3(g.N / 128, g.K / 128), 256, 0, st>>>(g.tw, g.tsB, g.tsG, g.K, w8, g.tw_wide4);
                Gemm g2 = with_rgrp(g);
                g2.tw = nullptr;
                g2.w = w8;
                g2.const_s = true;
                const bool use256 = ((g.N & 255) == 0) && (((g.N / 256) * gy) >= 2 * nsm);
                const int BN = use256 ? 256 : 128;
                const dim3 grid(g.N / BN, gy);
                if (rs.base) { if (use256) launch_tc05_cfg<256, true, false, true>(g2, rs, grid, st); else launch_tc05_cfg<128, true, false, true>(g2, rs, grid, st); }
                else if (g.bf16 == 2) { if (use256) launch_tc05_cfg<256, false, true, true>(g2, rs, grid, st); else launch_tc05_cfg<128, false, true, true>(g2, rs, grid, st); }
                else { if (use256) launch_tc05_cfg<256, false, false, true>(g2, rs, grid, st); else launch_tc05_cfg<128, false, false, true>(g2, rs, grid, st); }
                return true;
            }
        }
        const dim3 grid(g.N / 128, gy);
        const Gemm gr = with_rgrp(g);
        if (rs.base) launch_tr_tc05_cfg<true, false>(gr, rs, grid, st);
        else if (g.bf16 == 2) launch_tr_tc05_cfg<false, true>(gr, rs, grid, st);
        else launch_tr_tc05_cfg<false, false>(gr, rs, grid, st);
        return true;
    }
    if ((g.K & 127) != 0) return false;
    // Pointer 16B alignment for cp.async and 4B alignment for ws uint32 loads
    if ((reinterpret_cast<uintptr_t>(g.w) & 15u) != 0u) return false;
    if (g.w2 && (reinterpret_cast<uintptr_t>(g.w2) & 15u) != 0u) return false;
    const bool const_s = g.const_s && (!g.w2 || g.const_s2);
    if (!const_s)
    {
        if (!g.ws || (reinterpret_cast<uintptr_t>(g.ws) & 3u) != 0u) return false;
        if (g.w2 && (!g.ws2 || (reinterpret_cast<uintptr_t>(g.ws2) & 3u) != 0u)) return false;
    }
    const int RB = (g.M + 15) / 16;
    const int gy = (RB + 7) / 8;
    const int nb256 = (g.N + 255) / 256 + (g.w2 ? (g.N2 + 255) / 256 : 0);
    // Use BN=256 when grid still saturates all 20 SMs (nb256 * gy >= 2*nsm) and N % 256 == 0 (for paired g.w2)
    const bool use256 = (nb256 * gy >= 2 * nsm) && (!g.w2 || ((g.N & 255) == 0));
    const int BN = use256 ? 256 : 128;
    const int gx = (g.N + BN - 1) / BN + (g.w2 ? (g.N2 + BN - 1) / BN : 0);
    const dim3 grid(gx, gy);
    const Gemm gr = with_rgrp(g);
    const bool f32 = (g.bf16 == 2);

    if (rs.base)
    {
        if (use256) { if (const_s) launch_tc05_cfg<256, true, false, true>(gr, rs, grid, st); else launch_tc05_cfg<256, true, false, false>(gr, rs, grid, st); }
        else        { if (const_s) launch_tc05_cfg<128, true, false, true>(gr, rs, grid, st); else launch_tc05_cfg<128, true, false, false>(gr, rs, grid, st); }
        return true;
    }
    if (f32)
    {
        if (use256) { if (const_s) launch_tc05_cfg<256, false, true, true>(gr, rs, grid, st); else launch_tc05_cfg<256, false, true, false>(gr, rs, grid, st); }
        else        { if (const_s) launch_tc05_cfg<128, false, true, true>(gr, rs, grid, st); else launch_tc05_cfg<128, false, true, false>(gr, rs, grid, st); }
        return true;
    }
    if (use256) { if (const_s) launch_tc05_cfg<256, false, false, true>(gr, rs, grid, st); else launch_tc05_cfg<256, false, false, false>(gr, rs, grid, st); }
    else        { if (const_s) launch_tc05_cfg<128, false, false, true>(gr, rs, grid, st); else launch_tc05_cfg<128, false, false, false>(gr, rs, grid, st); }
    return true;
}

}  // namespace thor_tc05
