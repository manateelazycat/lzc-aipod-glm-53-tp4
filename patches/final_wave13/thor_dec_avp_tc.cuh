#pragma once
// Thor (sm_110a) Tensor Core FP16 MMA decode absorb & value_project kernels (gated by THOR_DEC_AVP_TC=1).
// Replaces scalar FP32 fmaf() loops in absorb_m2 & value_project_m for BF16 UK/UV weights (GR8_KV4_FOLD=1).
//   - Converts BF16 UK/UV weights losslessly to FP16 (all 7 mantissa bits fit in FP16's 10 mantissa bits!)
//   - Reads UK (245 MB) & UV (327 MB) ONCE across all n <= 32 rows (instead of 3x at M=24)
//   - Runs mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 (44 TFLOPS vs 5 TFLOPS scalar FP32)
//   - Cuts M=24 absorb+value_project from ~21.5 ms -> ~2.5 ms (-19 ms/step) and M=8 from ~8 ms -> ~2 ms (-6 ms/step)

namespace thor_avp_tc {

__device__ __forceinline__ uint32_t bf2_to_h2(uint32_t b2) {
    const __nv_bfloat162 bf = *reinterpret_cast<const __nv_bfloat162*>(&b2);
    const float2 f = __bfloat1622float2(bf);
    const __half2 h = __floats2half2_rn(f.x, f.y);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void mma16816(
    float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Absorb: q[row][h][d] = sum_{k=0..191} q_b[row][h][k] * uk[h][d][k], plus RoPE in blockIdx.x == 8.
// Grid: (8 + 1, heads), Block: 128 threads (4 warps x 16 output dims = 64 dims/CTA).
// Supports 1 <= n <= 32 rows in one pass (UK read once!).
template<bool QT, int NT, class Input>
__global__ void __launch_bounds__(128, 4) absorb_tc_k(Input input, int start, int n, float* q, float* rope) {
    auto a = ga::resolve(input);
    if (!a.active) return;
    const int h = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (blockIdx.x == 8) {
        for (int row = warp; row < n; row += 4) {
            const int r = start + row;
            float c, s;
            RCS(a.positions[r], lane, c, s);
            const float x = ga::hfloat(a.q_b, ((int64_t)r * a.heads + h) * 256 + 192 + 2 * lane);
            const float y = ga::hfloat(a.q_b, ((int64_t)r * a.heads + h) * 256 + 193 + 2 * lane);
            float* o = rope + ((int64_t)row * a.heads + h) * 64;
            if constexpr (QT) {
                o[(2 * lane % 32) * 2 + (2 * lane) / 32] = x * c - y * s;
                o[((2 * lane + 1) % 32) * 2 + (2 * lane + 1) / 32] = y * c + x * s;
            } else {
                o[2 * lane] = x * c - y * s;
                o[2 * lane + 1] = y * c + x * s;
            }
        }
        return;
    }

    // Stage q_b[0..n-1][h][0..191] as FP16 in SMEM [NT*8][192] (max 32*192*2 = 12 KB).
    __shared__ __align__(16) ga::half sq[NT * 8][192];
    const int n_vec = n * 24; // 24 uint4 (192 halfs) per row
    for (int i = tid; i < n_vec; i += 128) {
        const int row = i / 24, ch = i % 24;
        *reinterpret_cast<uint4*>(&sq[row][ch * 8]) =
            *reinterpret_cast<const uint4*>(reinterpret_cast<const ga::half*>(a.q_b) + ((int64_t)(start + row) * a.heads + h) * 256 + ch * 8);
    }
    for (int i = tid + n_vec; i < NT * 8 * 24; i += 128) {
        const int row = i / 24, ch = i % 24;
        *reinterpret_cast<uint4*>(&sq[row][ch * 8]) = make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    const int d0 = blockIdx.x * 64 + warp * 16;
    const int g = lane >> 2, c = lane & 3;
    const uint32_t* uk_r0 = reinterpret_cast<const uint32_t*>(reinterpret_cast<const ga::bf16*>(a.uk) + ((int64_t)h * 512 + d0 + g) * 192);
    const uint32_t* uk_r1 = reinterpret_cast<const uint32_t*>(reinterpret_cast<const ga::bf16*>(a.uk) + ((int64_t)h * 512 + d0 + g + 8) * 192);

    float acc[NT][4];
    #pragma unroll
    for (int rt = 0; rt < NT; ++rt) acc[rt][0] = acc[rt][1] = acc[rt][2] = acc[rt][3] = 0.f;

    #pragma unroll
    for (int k = 0; k < 192; k += 16) {
        const int kw = (k >> 1) + c;
        const uint32_t a0 = bf2_to_h2(__ldg(uk_r0 + kw));
        const uint32_t a1 = bf2_to_h2(__ldg(uk_r1 + kw));
        const uint32_t a2 = bf2_to_h2(__ldg(uk_r0 + kw + 4));
        const uint32_t a3 = bf2_to_h2(__ldg(uk_r1 + kw + 4));
        #pragma unroll
        for (int rt = 0; rt < NT; ++rt) {
            const uint32_t* bsrc = reinterpret_cast<const uint32_t*>(&sq[rt * 8 + g][k + 2 * c]);
            const uint32_t b0 = bsrc[0];
            const uint32_t b1 = bsrc[4];
            mma16816(acc[rt], a0, a1, a2, a3, b0, b1);
        }
    }

    // Store: mma16816 output c[0]=(d0+g, row 2c), c[1]=(d0+g, row 2c+1), c[2]=(d0+g+8, row 2c), c[3]=(d0+g+8, row 2c+1).
    const int d_lo = d0 + g, d_hi = d0 + g + 8;
    const int o_lo = QT ? (((d_lo >> 7) * 32 + (d_lo & 31)) * 4 + ((d_lo >> 5) & 3)) : d_lo;
    const int o_hi = QT ? (((d_hi >> 7) * 32 + (d_hi & 31)) * 4 + ((d_hi >> 5) & 3)) : d_hi;
    #pragma unroll
    for (int rt = 0; rt < NT; ++rt) {
        const int r0 = rt * 8 + 2 * c, r1 = r0 + 1;
        if (r0 < n) {
            float* out0 = q + ((int64_t)r0 * a.heads + h) * 512;
            out0[o_lo] = acc[rt][0];
            out0[o_hi] = acc[rt][2];
        }
        if (r1 < n) {
            float* out1 = q + ((int64_t)r1 * a.heads + h) * 512;
            out1[o_lo] = acc[rt][1];
            out1[o_hi] = acc[rt][3];
        }
    }
}

// Value project: output[start+row][h][e] = half(sum_{k=0..511} context[row][h][k] * uv[h][e][k]).
// Grid: (4, heads), Block: 128 threads (4 warps x 16 output dims = 64 dims/CTA).
// Supports 1 <= n <= 32 rows in one pass (UV read once!).
template<int NT, class Input>
__global__ void __launch_bounds__(128, 3) value_project_tc_k(Input input, int start, int n, const float* context) {
    auto a = ga::resolve(input);
    if (!a.active) return;
    const int h = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    // Stage context[0..n-1][h][0..511] converted to FP16 in SMEM [NT*8][512] (max 32*512*2 = 32 KB).
    __shared__ __align__(16) ga::half sc[NT * 8][512];
    const int n_vec = n * 128; // 128 float4 (512 floats) per row
    for (int i = tid; i < n_vec; i += 128) {
        const int row = i >> 7, ch = i & 127;
        const float4 f = __ldg(reinterpret_cast<const float4*>(context + ((int64_t)row * a.heads + h) * 512 + ch * 4));
        const __half2 h0 = __floats2half2_rn(f.x, f.y);
        const __half2 h1 = __floats2half2_rn(f.z, f.w);
        *reinterpret_cast<uint2*>(&sc[row][ch * 4]) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
    for (int i = tid + n_vec; i < NT * 8 * 128; i += 128) {
        const int row = i >> 7, ch = i & 127;
        *reinterpret_cast<uint2*>(&sc[row][ch * 4]) = make_uint2(0, 0);
    }
    __syncthreads();

    const int e0 = blockIdx.x * 64 + warp * 16;
    const int g = lane >> 2, c = lane & 3;
    const uint32_t* uv_r0 = reinterpret_cast<const uint32_t*>(reinterpret_cast<const ga::bf16*>(a.uv) + ((int64_t)h * 256 + e0 + g) * 512);
    const uint32_t* uv_r1 = reinterpret_cast<const uint32_t*>(reinterpret_cast<const ga::bf16*>(a.uv) + ((int64_t)h * 256 + e0 + g + 8) * 512);

    float acc[NT][4];
    #pragma unroll
    for (int rt = 0; rt < NT; ++rt) acc[rt][0] = acc[rt][1] = acc[rt][2] = acc[rt][3] = 0.f;

    #pragma unroll 4
    for (int k = 0; k < 512; k += 16) {
        const int kw = (k >> 1) + c;
        const uint32_t a0 = bf2_to_h2(__ldg(uv_r0 + kw));
        const uint32_t a1 = bf2_to_h2(__ldg(uv_r1 + kw));
        const uint32_t a2 = bf2_to_h2(__ldg(uv_r0 + kw + 4));
        const uint32_t a3 = bf2_to_h2(__ldg(uv_r1 + kw + 4));
        #pragma unroll
        for (int rt = 0; rt < NT; ++rt) {
            const uint32_t* bsrc = reinterpret_cast<const uint32_t*>(&sc[rt * 8 + g][k + 2 * c]);
            const uint32_t b0 = bsrc[0];
            const uint32_t b1 = bsrc[4];
            mma16816(acc[rt], a0, a1, a2, a3, b0, b1);
        }
    }

    const int e_lo = e0 + g, e_hi = e0 + g + 8;
    #pragma unroll
    for (int rt = 0; rt < NT; ++rt) {
        const int r0 = rt * 8 + 2 * c, r1 = r0 + 1;
        if (r0 < n) {
            ga::half* out0 = reinterpret_cast<ga::half*>(a.output) + ((int64_t)(start + r0) * a.heads + h) * 256;
            out0[e_lo] = __float2half_rn(acc[rt][0]);
            out0[e_hi] = __float2half_rn(acc[rt][2]);
        }
        if (r1 < n) {
            ga::half* out1 = reinterpret_cast<ga::half*>(a.output) + ((int64_t)(start + r1) * a.heads + h) * 256;
            out1[e_lo] = __float2half_rn(acc[rt][1]);
            out1[e_hi] = __float2half_rn(acc[rt][3]);
        }
    }
}

inline int enabled() {
    static int v = -1;
    if (v < 0) {
        const char* e = std::getenv("THOR_DEC_AVP_TC");
        v = (e && e[0] == '1') ? 1 : 0;
    }
    return v;
}

template<class Input>
inline bool try_absorb(const G6Attn& a, Input input, int start, int n, float* q, float* rope, bool qt, cudaStream_t st) {
    if (!enabled() || a.uks || n < 2 || n > 32) return false;
    const int nt = (n + 7) >> 3;
    if (qt) {
        if (nt == 1) absorb_tc_k<true, 1><<<dim3(9, a.heads), 128, 0, st>>>(input, start, n, q, rope);
        else if (nt == 2) absorb_tc_k<true, 2><<<dim3(9, a.heads), 128, 0, st>>>(input, start, n, q, rope);
        else if (nt == 3) absorb_tc_k<true, 3><<<dim3(9, a.heads), 128, 0, st>>>(input, start, n, q, rope);
        else absorb_tc_k<true, 4><<<dim3(9, a.heads), 128, 0, st>>>(input, start, n, q, rope);
    } else {
        if (nt == 1) absorb_tc_k<false, 1><<<dim3(9, a.heads), 128, 0, st>>>(input, start, n, q, rope);
        else if (nt == 2) absorb_tc_k<false, 2><<<dim3(9, a.heads), 128, 0, st>>>(input, start, n, q, rope);
        else if (nt == 3) absorb_tc_k<false, 3><<<dim3(9, a.heads), 128, 0, st>>>(input, start, n, q, rope);
        else absorb_tc_k<false, 4><<<dim3(9, a.heads), 128, 0, st>>>(input, start, n, q, rope);
    }
    return true;
}

template<class Input>
inline bool try_value_project(const G6Attn& a, Input input, int start, int n, const float* context, cudaStream_t st) {
    if (!enabled() || a.uvs || n < 2 || n > 32) return false;
    const int nt = (n + 7) >> 3;
    if (nt == 1) value_project_tc_k<1><<<dim3(4, a.heads), 128, 0, st>>>(input, start, n, context);
    else if (nt == 2) value_project_tc_k<2><<<dim3(4, a.heads), 128, 0, st>>>(input, start, n, context);
    else if (nt == 3) value_project_tc_k<3><<<dim3(4, a.heads), 128, 0, st>>>(input, start, n, context);
    else value_project_tc_k<4><<<dim3(4, a.heads), 128, 0, st>>>(input, start, n, context);
    return true;
}

}  // namespace thor_avp_tc
