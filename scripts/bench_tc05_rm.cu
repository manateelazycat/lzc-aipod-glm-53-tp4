// Benchmark: baseline mma_mx8 vs optimized sm_110a tcgen05 MXFP8 UMMA (L2-swizzled + batched scale loads + BN=128/256)
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp16_cg(uint32_t dst, const void* src, bool pred) {
    if (pred) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
    else asm volatile("st.shared.v4.u32 [%0], {0,0,0,0};\n" :: "r"(dst) : "memory");
}
__device__ __forceinline__ uint64_t tc05_desc_sw64(uint32_t smem_ptr) {
    uint64_t d = (uint64_t)((smem_ptr >> 4) & 0x3FFFu);
    d |= (uint64_t)1u << 16;
    d |= (uint64_t)32u << 32;
    d |= (uint64_t)1u << 46;
    d |= (uint64_t)4u << 61;
    return d;
}
__device__ __forceinline__ uint32_t tc05_idesc_mxf8(int M, int N, int a_sf_id, int b_sf_id) {
    uint32_t d = 0;
    d |= (b_sf_id & 3u) << 4;
    d |= ((N >> 3) & 0x3Fu) << 17;
    d |= 1u << 23;
    d |= ((M >> 4) & 0x1Fu) << 24;
    d |= (a_sf_id & 3u) << 29;
    return d;
}
__device__ __forceinline__ void tc05_mbar_init(uint32_t m, uint32_t c = 1) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(m), "r"(c) : "memory");
}
__device__ __forceinline__ void tc05_mbar_wait(uint32_t m, uint32_t par) {
    asm volatile("{\n .reg .pred p;\n L0:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 10000000;\n @!p bra L0;\n}" :: "r"(m), "r"(par) : "memory");
}
__device__ __forceinline__ void tc05_alloc(uint32_t dst, uint32_t ncols) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(dst), "r"(ncols) : "memory");
}
__device__ __forceinline__ void tc05_dealloc(uint32_t tbase, uint32_t ncols) {
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tbase), "r"(ncols) : "memory");
}
__device__ __forceinline__ void tc05_st_x4(uint32_t warp, uint32_t tcol, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1,%2,%3,%4};"
                 :: "r"(((32u * warp) << 16) | tcol), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void tc05_ld_x8(uint32_t warp, uint32_t tcol, uint32_t (&r)[8]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
                 : "r"(((32u * warp) << 16) | tcol) : "memory");
}
__device__ __forceinline__ uint32_t tc05_elect() {
    uint32_t ep;
    asm volatile("{\n .reg .pred p;\n elect.sync _|p, -1;\n selp.u32 %0, 1, 0, p;\n}" : "=r"(ep));
    return ep;
}
__device__ __forceinline__ void tc05_mma_mxf8(uint32_t tc, uint64_t da, uint64_t db, uint32_t idesc,
                                              uint32_t tsfa, uint32_t tsfb, uint32_t acc) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %6, 0;\n"
                 "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X [%0], %1, %2, %3, [%4], [%5], p;\n}"
                 :: "r"(tc), "l"(da), "l"(db), "r"(idesc), "r"(tsfa), "r"(tsfb), "r"(acc) : "memory");
}
__device__ __forceinline__ void tc05_commit(uint32_t m) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(m) : "memory");
}

// Fast tcgen05 MXFP8 GEMM reading row-major A [M][K], As [M][K/32], W [N][K], Ws [N][K/32]
// Uses 4x K-batching for scales (8 bytes = 4 kt steps = 256 K loaded per 1 uint64!) + column-major L2 raster!
template <int BN, int STAGES>
__global__ void __launch_bounds__(128, (BN == 128 ? 2 : 1))
k_tc05_rm_mx8(const uint8_t* __restrict__ a, const uint8_t* __restrict__ as,
              const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
              float* __restrict__ y, int M, int N, int K) {
    constexpr int BM = 128, NTH = 128, CP_AHEAD = STAGES - 2;
    constexpr int SA = BM * 64, SB = BN * 64, STG = SA + SB;
    constexpr int ACH = BM * 4 / NTH, BCH = BN * 4 / NTH;
    constexpr int NQ = BN / 32;
    constexpr uint32_t TMEM_COLS = (BN == 128) ? 256u : 512u;
    constexpr uint32_t SF_STRIDE = (BN == 128) ? 8u : 12u;

    extern __shared__ __align__(1024) uint8_t sm[];
    const size_t ctrl_off = size_t(STAGES) * STG;
    uint64_t* mbar = reinterpret_cast<uint64_t*>(sm + ctrl_off);
    uint32_t* tbase_p = reinterpret_cast<uint32_t*>(mbar + STAGES);

    // L2-friendly swizzled raster: by fastest (reuses W across all M tiles!)
    const int lin = blockIdx.y * gridDim.x + blockIdx.x;
    const int by = lin % gridDim.y;
    const int bx = lin / gridDim.y;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int S = K / 32, KT = K / 64;
    const int m0 = by * BM, n0 = bx * BN;

    if (tid < STAGES) tc05_mbar_init(smem_u32(mbar + tid), 1);
    if (warp == 0) tc05_alloc(smem_u32(tbase_p), TMEM_COLS);

    const uint8_t* asrc[ACH];
    uint32_t adst[ACH];
    bool aok[ACH];
    #pragma unroll
    for (int j = 0; j < ACH; ++j) {
        const int i = tid + j * NTH, r = i >> 2, c = i & 3;
        aok[j] = (m0 + r < M);
        asrc[j] = a + size_t(aok[j] ? (m0 + r) : 0) * K + c * 16;
        adst[j] = r * 64 + ((c ^ ((r >> 1) & 3)) << 4);
    }
    const uint8_t* bsrc[BCH];
    uint32_t bdst[BCH];
    bool bok[BCH];
    #pragma unroll
    for (int j = 0; j < BCH; ++j) {
        const int i = tid + j * NTH, r = i >> 2, c = i & 3;
        bok[j] = (n0 + r < N);
        bsrc[j] = w + size_t(bok[j] ? (n0 + r) : 0) * K + c * 16;
        bdst[j] = SA + r * 64 + ((c ^ ((r >> 1) & 3)) << 4);
    }

    // Batch 4 kt-steps (8 scale bytes = 1 uint2/uint64) at once!
    const uint64_t* sfa_p[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int r = m0 + q * 32 + lane;
        sfa_p[q] = (r < M) ? reinterpret_cast<const uint64_t*>(as + size_t(r) * S) : nullptr;
    }
    const uint64_t* sfb_p[NQ];
    #pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const int n = n0 + q * 32 + lane;
        sfb_p[q] = (n < N) ? reinterpret_cast<const uint64_t*>(ws + size_t(n) * S) : nullptr;
    }

    const uint32_t s_base = smem_u32(sm);
    auto load_ab = [&](int kt, int buf) {
        const uint32_t s0 = s_base + buf * STG;
        #pragma unroll
        for (int j = 0; j < ACH; ++j) cp16_cg(s0 + adst[j], asrc[j] + kt * 64, aok[j]);
        #pragma unroll
        for (int j = 0; j < BCH; ++j) cp16_cg(s0 + bdst[j], bsrc[j] + kt * 64, bok[j]);
    };

    #pragma unroll
    for (int s = 0; s < CP_AHEAD; ++s) {
        if (s < KT) load_ab(s, s);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }

    uint64_t sfa_b[4], sfb_b[NQ];
    #pragma unroll
    for (int q = 0; q < 4; ++q) sfa_b[q] = sfa_p[q] ? __ldg(sfa_p[q]) : 0x7f7f7f7f7f7f7f7full;
    #pragma unroll
    for (int q = 0; q < NQ; ++q) sfb_b[q] = sfb_p[q] ? __ldg(sfb_p[q]) : 0x7f7f7f7f7f7f7f7full;

    __syncthreads();
    const uint32_t tbase = *tbase_p, t_c = tbase;
    const uint32_t mbar_base = smem_u32(mbar);

    for (int kt = 0; kt < KT; ++kt) {
        const int buf = kt % STAGES;
        const int sub = kt & 3;
        const uint32_t t_sfa = tbase + BN + buf * SF_STRIDE;
        const uint32_t t_sfb = t_sfa + 4;
        if (sub == 0 && kt > 0) {
            const int blk = kt >> 2;
            #pragma unroll
            for (int q = 0; q < 4; ++q) sfa_b[q] = sfa_p[q] ? __ldg(sfa_p[q] + blk) : 0x7f7f7f7f7f7f7f7full;
            #pragma unroll
            for (int q = 0; q < NQ; ++q) sfb_b[q] = sfb_p[q] ? __ldg(sfb_p[q] + blk) : 0x7f7f7f7f7f7f7f7full;
        }
        const int sh = sub * 16;
        tc05_st_x4(warp, t_sfa, uint32_t(sfa_b[0] >> sh), uint32_t(sfa_b[1] >> sh), uint32_t(sfa_b[2] >> sh), uint32_t(sfa_b[3] >> sh));
        tc05_st_x4(warp, t_sfb, uint32_t(sfb_b[0] >> sh), uint32_t(sfb_b[1] >> sh), uint32_t(sfb_b[2] >> sh), uint32_t(sfb_b[3] >> sh));
        if constexpr (BN == 256)
            tc05_st_x4(warp, t_sfb + 4, uint32_t(sfb_b[4] >> sh), uint32_t(sfb_b[5] >> sh), uint32_t(sfb_b[6] >> sh), uint32_t(sfb_b[7] >> sh));

        asm volatile("cp.async.wait_group %0;\n" :: "n"(CP_AHEAD - 1) : "memory");
        if (kt >= 2 && tid == 0) {
            const int old = kt - 2;
            tc05_mbar_wait(mbar_base + (old % STAGES) * 8, (old / STAGES) & 1u);
        }
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

        if (warp == 0 && tc05_elect()) {
            const uint32_t sa0 = s_base + buf * STG, sb0 = sa0 + SA;
            tc05_mma_mxf8(t_c, tc05_desc_sw64(sa0),      tc05_desc_sw64(sb0),      tc05_idesc_mxf8(128, BN, 0, 0), t_sfa, t_sfb, kt > 0 ? 1u : 0u);
            tc05_mma_mxf8(t_c, tc05_desc_sw64(sa0 + 32), tc05_desc_sw64(sb0 + 32), tc05_idesc_mxf8(128, BN, 1, 1), t_sfa, t_sfb, 1u);
            tc05_commit(mbar_base + buf * 8);
        }
        const int nk = kt + CP_AHEAD;
        if (nk < KT) load_ab(nk, nk % STAGES);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }

    if (tid == 0) {
        for (int rem = max(0, KT - 2); rem < KT; ++rem)
            tc05_mbar_wait(mbar_base + (rem % STAGES) * 8, (rem / STAGES) & 1u);
    }
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    const int r_dp = 32 * warp + lane;
    #pragma unroll
    for (int c = 0; c < BN; c += 8) {
        uint32_t v[8];
        tc05_ld_x8(warp, t_c + c, v);
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
        if (m0 + r_dp < M && n0 + c < N) {
            float* dst = y + size_t(m0 + r_dp) * N + n0 + c;
            *reinterpret_cast<uint4*>(dst) = make_uint4(v[0], v[1], v[2], v[3]);
            *reinterpret_cast<uint4*>(dst + 4) = make_uint4(v[4], v[5], v[6], v[7]);
        }
    }
    __syncthreads();
    if (warp == 0) tc05_dealloc(tbase, TMEM_COLS);
}

int main() {
    const int M = 1024, N = 4096, K = 6144;
    const int S = K / 32;
    uint8_t *d_a, *d_as, *d_w, *d_ws;
    float *d_y;
    cudaMalloc(&d_a, size_t(M) * K);
    cudaMalloc(&d_as, size_t(M) * S);
    cudaMalloc(&d_w, size_t(N) * K);
    cudaMalloc(&d_ws, size_t(N) * S);
    cudaMalloc(&d_y, size_t(M) * N * sizeof(float));
    cudaMemset(d_a, 0x38, size_t(M) * K);
    cudaMemset(d_as, 127, size_t(M) * S);
    cudaMemset(d_w, 0x38, size_t(N) * K);
    cudaMemset(d_ws, 127, size_t(N) * S);

    auto run_cfg = [&](auto tag, int bn, int stages) {
        constexpr int BN = decltype(tag)::first_type::value;
        constexpr int ST = decltype(tag)::second_type::value;
        const size_t smem = size_t(ST) * (128 + BN) * 64 + ST * 8 + 16;
        cudaFuncSetAttribute(k_tc05_rm_mx8<BN, ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem));
        dim3 grid((N + BN - 1) / BN, (M + 127) / 128);
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        for (int i = 0; i < 10; ++i) k_tc05_rm_mx8<BN, ST><<<grid, 128, smem>>>(d_a, d_as, d_w, d_ws, d_y, M, N, K);
        cudaEventRecord(e0);
        for (int i = 0; i < 50; ++i) k_tc05_rm_mx8<BN, ST><<<grid, 128, smem>>>(d_a, d_as, d_w, d_ws, d_y, M, N, K);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        double tflops = (2.0 * M * N * K) / ((ms / 50.0) * 1e9);
        printf("tc05_rm_mx8 BN=%3d ST=%d (1024x4096x6144): %.3f ms | %6.1f TFLOPS\n", bn, stages, ms / 50.0, tflops);
    };
    run_cfg(std::pair<std::integral_constant<int, 128>, std::integral_constant<int, 4>>{}, 128, 4);
    run_cfg(std::pair<std::integral_constant<int, 128>, std::integral_constant<int, 6>>{}, 128, 6);
    run_cfg(std::pair<std::integral_constant<int, 256>, std::integral_constant<int, 4>>{}, 256, 4);
    run_cfg(std::pair<std::integral_constant<int, 256>, std::integral_constant<int, 6>>{}, 256, 6);
    return 0;
}
