// Standalone sm_110a tcgen05 UMMA MXFP8 GEMM verification & benchmark against gr8's exact g.x8 528B record layout.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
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
    d |= 1u << 23; // UE8M0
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

// K-major SWIZZLE_64B byte offset for row r, byte col k (k % 4 == 0, k in 0..60)
__device__ __forceinline__ uint32_t sw64_off(int r, int k) {
    const int c = k >> 4;
    return uint32_t(r * 64 + ((c ^ ((r >> 1) & 3)) << 4) + (k & 15));
}

constexpr int REC = 528;

// Exact drop-in kernel reading gr8's x8 [ceil(M/16)][K/32][528B], w [N][K], ws [N][K/32] -> y [M][N] fp32
template <int BN, int STAGES>
__global__ void __launch_bounds__(128, (BN == 128 ? 2 : 1))
k_tc05_gr8_mx8(const uint8_t* __restrict__ x8, const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
               float* __restrict__ y, int M, int N, int K) {
    constexpr int BM = 128, NTH = 128, CP_AHEAD = STAGES - 2;
    constexpr int SA = BM * 64, SB = BN * 64, STG = SA + SB;
    constexpr int BCH = BN * 4 / NTH;
    constexpr int NQ = BN / 32;
    constexpr uint32_t TMEM_COLS = (BN == 128) ? 256u : 512u;
    constexpr uint32_t SF_STRIDE = (BN == 128) ? 8u : 12u;

    extern __shared__ __align__(1024) uint8_t sm[];
    const size_t ctrl_off = size_t(STAGES) * STG;
    uint64_t* mbar = reinterpret_cast<uint64_t*>(sm + ctrl_off);
    uint32_t* tbase_p = reinterpret_cast<uint32_t*>(mbar + STAGES);

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int S = K / 32, KT = K / 64, RB = (M + 15) / 16;
    const int rb0 = blockIdx.y * 8;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;

    if (tid < STAGES) tc05_mbar_init(smem_u32(mbar + tid), 1);
    if (warp == 0) tc05_alloc(smem_u32(tbase_p), TMEM_COLS);

    // Precompute B cp.async pointers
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

    // Precompute A unpack indices: 128 threads unpack 8 rbs x 2 ks = 16 records (512 lane-chunks = 4 chunks/thread)
    // Assign tid -> (rb_l, k_j, l): 4 iterations over rb_pair = 0..3 -> rb_l = rb_pair*2 + (warp>>1), k_j = warp&1, l = lane
    // Each lane l = rr_lo*4 + cc holds 4 x uint32:
    //   x: (row = rb_l*16 + rr_lo,     k = k_j*32 + cc*4)
    //   y: (row = rb_l*16 + rr_lo + 8, k = k_j*32 + cc*4)
    //   z: (row = rb_l*16 + rr_lo,     k = k_j*32 + 16 + cc*4)
    //   w: (row = rb_l*16 + rr_lo + 8, k = k_j*32 + 16 + cc*4)
    const int rr_lo = lane >> 2, cc = lane & 3;
    const int k_j = warp & 1, rb_odd = warp >> 1;
    uint32_t a_dst_x[4], a_dst_y[4], a_dst_z[4], a_dst_w[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int rb_l = p * 2 + rb_odd;
        const int r0 = rb_l * 16 + rr_lo;
        const int r1 = r0 + 8;
        const int k0 = k_j * 32 + cc * 4;
        const int k1 = k0 + 16;
        a_dst_x[p] = sw64_off(r0, k0);
        a_dst_y[p] = sw64_off(r1, k0);
        a_dst_z[p] = sw64_off(r0, k1);
        a_dst_w[p] = sw64_off(r1, k1);
    }

    const uint32_t s_base = smem_u32(sm);

    auto load_b = [&](int kt, int buf) {
        const uint32_t s0 = s_base + buf * STG;
        #pragma unroll
        for (int j = 0; j < BCH; ++j) cp16_cg(s0 + bdst[j], bsrc[j] + kt * 64, bok[j]);
    };

    auto load_a = [&](int kt, int buf) {
        uint8_t* a_buf = sm + buf * STG;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int rb_l = p * 2 + rb_odd;
            const int rb = rb0 + rb_l;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (rb < RB) {
                const uint8_t* rec = x8 + (size_t(rb) * S + kt * 2 + k_j) * REC;
                v = __ldg(reinterpret_cast<const uint4*>(rec + lane * 16));
            }
            *reinterpret_cast<uint32_t*>(a_buf + a_dst_x[p]) = v.x;
            *reinterpret_cast<uint32_t*>(a_buf + a_dst_y[p]) = v.y;
            *reinterpret_cast<uint32_t*>(a_buf + a_dst_z[p]) = v.z;
            *reinterpret_cast<uint32_t*>(a_buf + a_dst_w[p]) = v.w;
        }
    };

    // Scale pointers
    const uint8_t* sfb_row[NQ];
    #pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const int n = n0 + q * 32 + lane;
        sfb_row[q] = (n < N) ? (ws + size_t(n) * S) : nullptr;
    }

    auto load_sf = [&](int kt, uint32_t (&sfa)[4], uint32_t (&sfb)[NQ]) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int r = q * 32 + lane;
            const int rb = rb0 + (r >> 4);
            const int rr = r & 15;
            if (rb < RB) {
                const uint8_t s0 = __ldg(x8 + (size_t(rb) * S + kt * 2) * REC + 512 + rr);
                const uint8_t s1 = __ldg(x8 + (size_t(rb) * S + kt * 2 + 1) * REC + 512 + rr);
                sfa[q] = uint32_t(s0) | (uint32_t(s1) << 8);
            } else {
                sfa[q] = 0x7f7fu;
            }
        }
        #pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (sfb_row[q]) {
                sfb[q] = uint32_t(__ldg(reinterpret_cast<const uint16_t*>(sfb_row[q] + kt * 2)));
            } else {
                sfb[q] = 0x7f7fu;
            }
        }
    };

    // Prime pipeline
    #pragma unroll
    for (int s = 0; s < CP_AHEAD; ++s) {
        if (s < KT) {
            load_b(s, s);
            load_a(s, s);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    uint32_t sfa_n[4], sfb_n[NQ];
    if (0 < KT) load_sf(0, sfa_n, sfb_n);

    __syncthreads();
    const uint32_t tbase = *tbase_p, t_c = tbase;
    const uint32_t mbar_base = smem_u32(mbar);

    for (int kt = 0; kt < KT; ++kt) {
        const int buf = kt % STAGES;
        const uint32_t t_sfa = tbase + BN + buf * SF_STRIDE;
        const uint32_t t_sfb = t_sfa + 4;
        tc05_st_x4(warp, t_sfa, sfa_n[0], sfa_n[1], sfa_n[2], sfa_n[3]);
        tc05_st_x4(warp, t_sfb, sfb_n[0], sfb_n[1], sfb_n[2], sfb_n[3]);
        if constexpr (BN == 256) tc05_st_x4(warp, t_sfb + 4, sfb_n[4], sfb_n[5], sfb_n[6], sfb_n[7]);
        if (kt + 1 < KT) load_sf(kt + 1, sfa_n, sfb_n);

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
        if (nk < KT) {
            load_b(nk, nk % STAGES);
            load_a(nk, nk % STAGES);
        }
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
            for (int i = 0; i < 8; ++i)
                if (n0 + c + i < N) dst[i] = __uint_as_float(v[i]);
        }
    }
    __syncthreads();
    if (warp == 0) tc05_dealloc(tbase, TMEM_COLS);
}

// Reference CPU decode of E4M3 byte
static float e4m3_to_f32(uint8_t b) {
    int s = (b >> 7) & 1;
    int e = (b >> 3) & 15;
    int m = b & 7;
    if (e == 15 && m == 7) return NAN;
    float v = (e == 0) ? ldexpf(float(m), -9) : ldexpf(float(8 + m), e - 10);
    return s ? -v : v;
}

int main() {
    const int M = 1024, N = 4096, K = 6144;
    const int S = K / 32, RB = (M + 15) / 16;
    std::vector<uint8_t> h_a(size_t(M) * K), h_as(size_t(M) * S), h_w(size_t(N) * K), h_ws(size_t(N) * S);
    std::vector<uint8_t> h_x8(size_t(RB) * S * REC, 0);

    srand(42);
    for (auto& v : h_a) v = uint8_t((rand() % 112) | ((rand() & 1) << 7)); // finite E4M3
    for (auto& v : h_w) v = uint8_t((rand() % 112) | ((rand() & 1) << 7));
    for (auto& v : h_as) v = uint8_t(124 + (rand() % 7));
    for (auto& v : h_ws) v = uint8_t(124 + (rand() % 7));

    // Pack h_a + h_as into gr8's exact 528B record layout
    for (int row = 0; row < M; ++row) {
        const int rb = row >> 4, rr = row & 15;
        for (int s = 0; s < S; ++s) {
            uint8_t* rec = h_x8.data() + (size_t(rb) * S + s) * REC;
            for (int h = 0; h < 2; ++h)
                for (int cc = 0; cc < 4; ++cc)
                    for (int i = 0; i < 4; ++i)
                        rec[((rr & 7) * 4 + cc) * 16 + (h * 2 + (rr >> 3)) * 4 + i] = h_a[size_t(row) * K + s * 32 + h * 16 + cc * 4 + i];
            rec[512 + rr] = h_as[size_t(row) * S + s];
        }
    }

    uint8_t *d_x8, *d_w, *d_ws;
    float *d_y;
    cudaMalloc(&d_x8, h_x8.size());
    cudaMalloc(&d_w, h_w.size());
    cudaMalloc(&d_ws, h_ws.size());
    cudaMalloc(&d_y, size_t(M) * N * sizeof(float));
    cudaMemcpy(d_x8, h_x8.data(), h_x8.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ws, h_ws.data(), h_ws.size(), cudaMemcpyHostToDevice);

    constexpr int BN = 128, STAGES = 4;
    const size_t smem = size_t(STAGES) * (128 + BN) * 64 + STAGES * 8 + 16;
    cudaFuncSetAttribute(k_tc05_gr8_mx8<BN, STAGES>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem));
    dim3 grid((N + BN - 1) / BN, (M + 127) / 128);
    k_tc05_gr8_mx8<BN, STAGES><<<grid, 128, smem>>>(d_x8, d_w, d_ws, d_y, M, N, K);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) { fprintf(stderr, "CUDA ERR: %s\n", cudaGetErrorString(err)); return 1; }

    std::vector<float> h_y(size_t(M) * N);
    cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost);

    // Verify 64 random (row, col) elements against exact CPU MXFP8 reference
    double max_rel = 0.0, max_abs = 0.0;
    for (int t = 0; t < 64; ++t) {
        int r = rand() % M, c = rand() % N;
        double ref = 0.0;
        for (int s = 0; s < S; ++s) {
            double blk = 0.0;
            for (int i = 0; i < 32; ++i)
                blk += double(e4m3_to_f32(h_a[size_t(r) * K + s * 32 + i])) * double(e4m3_to_f32(h_w[size_t(c) * K + s * 32 + i]));
            double sa = ldexp(1.0, int(h_as[size_t(r) * S + s]) - 127);
            double sb = ldexp(1.0, int(h_ws[size_t(c) * S + s]) - 127);
            ref += blk * sa * sb;
        }
        double got = h_y[size_t(r) * N + c];
        double ae = fabs(got - ref);
        double re = ae / fmax(fabs(ref), 1e-6);
        if (ae > max_abs) max_abs = ae;
        if (re > max_rel) max_rel = re;
    }
    printf("tc05_gr8_mx8 (1024x4096x6144) max_abs=%.6e max_rel=%.6e\n", max_abs, max_rel);

    // Benchmark TFLOPS!
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int i = 0; i < 5; ++i) k_tc05_gr8_mx8<BN, STAGES><<<grid, 128, smem>>>(d_x8, d_w, d_ws, d_y, M, N, K);
    cudaEventRecord(e0);
    for (int i = 0; i < 50; ++i) k_tc05_gr8_mx8<BN, STAGES><<<grid, 128, smem>>>(d_x8, d_w, d_ws, d_y, M, N, K);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    double tflops = (2.0 * M * N * K) / ((ms / 50.0) * 1e9);
    printf("tc05_gr8_mx8 BN=128 STAGES=4: %.3f ms | %.1f TFLOPS\n", ms / 50.0, tflops);
    return (max_rel < 1e-4) ? 0 : 1;
}
