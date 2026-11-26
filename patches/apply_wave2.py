#!/usr/bin/env python3
"""Apply Wave 2 Thor sm_110a optimizations on rank0 (/home/nvidia/gr8_thor):
1. bind_prefill_wt.cuh: lower tcgen05 MoE threshold from A.M >= 256 -> A.M >= thor_tc05_wt::min_m() (default 16).
2. thor_tc05_idx.cuh: add cudaFuncAttributePreferredSharedMemoryCarveout = cudaSharedmemCarveoutMaxShared.
3. thor_tc05_mx8.cuh: add PreferredSharedMemoryCarveout to launch_tc05_cfg + replace slow k_gemm_tr_tc05 with
   2-step Decode-Once (k_decode_tr4_to_e4 -> stream-keyed E4M3 scratch -> launch_tc05_cfg<256, CONST_S=true>).
"""
from pathlib import Path

ROOT = Path("/home/nvidia/gr8_thor/engine")

# 1) bind_prefill_wt.cuh
p = ROOT / "kernels/bind_prefill_wt.cuh"
s = p.read_text()
old1 = "if (thor_tc05_wt::fc1_enabled() && !A.k2 && WT_R == 128 && A.M >= 256)"
new1 = "if (thor_tc05_wt::fc1_enabled() && !A.k2 && WT_R == 128 && A.M >= thor_tc05_wt::min_m())"
old2 = "if (thor_tc05_wt::fc2_enabled() && !A.k2 && WT_R == 128 && A.M >= 256)"
new2 = "if (thor_tc05_wt::fc2_enabled() && !A.k2 && WT_R == 128 && A.M >= thor_tc05_wt::min_m())"
if old1 in s:
    s = s.replace(old1, new1)
else:
    assert new1 in s, "bind_prefill_wt fc1 hook not found"
if old2 in s:
    s = s.replace(old2, new2)
else:
    assert new2 in s, "bind_prefill_wt fc2 hook not found"
p.write_text(s)
print("[ok] bind_prefill_wt.cuh")

# 2) thor_tc05_idx.cuh
p = ROOT / "attn/thor_tc05_idx.cuh"
s = p.read_text()
old_idx = "    static const bool once =\n        cudaFuncSetAttribute(idx_score_tc05_n128, cudaFuncAttributeMaxDynamicSharedMemorySize, int(IDX_TC05_SMEM)) == cudaSuccess;"
new_idx = (
    "    static const bool once = []() {\n"
    "        cudaFuncSetAttribute(idx_score_tc05_n128, cudaFuncAttributeMaxDynamicSharedMemorySize, int(IDX_TC05_SMEM));\n"
    "        cudaFuncSetAttribute(idx_score_tc05_n128, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);\n"
    "        return true;\n"
    "    }();"
)
if old_idx in s:
    s = s.replace(old_idx, new_idx)
else:
    assert "PreferredSharedMemoryCarveout" in s, "thor_tc05_idx hook not found"
p.write_text(s)
print("[ok] thor_tc05_idx.cuh")

# 3) thor_tc05_mx8.cuh
p = ROOT / "kernels/thor_tc05_mx8.cuh"
s = p.read_text()
# 3a) Add PreferredSharedMemoryCarveout to launch_tc05_cfg
old_cfg = "        cudaFuncSetAttribute(k_gemm_mx8_tc05<BN, ST, RS, F32, CONST_S>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(SMEM));"
new_cfg = (
    "        cudaFuncSetAttribute(k_gemm_mx8_tc05<BN, ST, RS, F32, CONST_S>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(SMEM));\n"
    "        cudaFuncSetAttribute(k_gemm_mx8_tc05<BN, ST, RS, F32, CONST_S>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);"
)
if new_cfg not in s:
    assert old_cfg in s, "launch_tc05_cfg hook not found"
    s = s.replace(old_cfg, new_cfg, 1)

# 3b) Add k_decode_tr4_to_e4 + stream-keyed scratch + hook g.tw in try_launch
marker = "inline int tc05_tr_enabled()"
if "k_decode_tr4_to_e4" not in s:
    assert marker in s, "tc05_tr_enabled not found"
    decode_once_code = r'''// Fast 256-thread coalesced decode of dense trellis K4 (g.tw) -> [N][K] row-major E4M3 scratch (16 KB SMEM/CTA).
// Decodes o_proj ONCE (~0.15 ms) instead of 16x across M-tiles, then feeds k_gemm_mx8_tc05<256, CONST_S=true> (~0.55 ms)!
__global__ void __launch_bounds__(256, 4)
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

'''
    s = s.replace(marker, decode_once_code + marker, 1)

old_tw = """    if (g.tw)
    {
#if G6_MODEL_FLASH
        if (g.h16) return false;
#endif
        if (!tc05_tr_enabled() || g.w2 || (g.K & 127) != 0 || (g.N & 127) != 0) return false;
        const int RB = (g.M + 15) / 16;
        const dim3 grid(g.N / 128, (RB + 7) / 8);
        const Gemm gr = with_rgrp(g);
        if (rs.base) launch_tr_tc05_cfg<true, false>(gr, rs, grid, st);
        else if (g.bf16 == 2) launch_tr_tc05_cfg<false, true>(gr, rs, grid, st);
        else launch_tr_tc05_cfg<false, false>(gr, rs, grid, st);
        return true;
    }"""

new_tw = """    if (g.tw)
    {
#if G6_MODEL_FLASH
        if (g.h16) return false;
#endif
        if (!tc05_tr_enabled() || g.w2 || (g.K & 127) != 0 || (g.N & 127) != 0) return false;
        const int RB = (g.M + 15) / 16;
        const int gy = (RB + 7) / 8;
        // For M >= 512 (gy >= 4), decode K4 -> E4M3 ONCE (~0.15 ms) and run 515 TFLOPS BN=256 MXFP8 UMMA (~0.55 ms)!
        if (g.M >= 512)
        {
            uint8_t* w8 = tr_e4_scratch(st, static_cast<size_t>(g.N) * g.K);
            if (w8)
            {
                k_decode_tr4_to_e4<<<dim3(g.N / 128, g.K / 128), 256, 0, st>>>(g.tw, g.tsB, g.tsG, g.K, w8);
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
    }"""

if "k_decode_tr4_to_e4<<<" not in s:
    assert old_tw in s, "try_launch g.tw hook not found"
    s = s.replace(old_tw, new_tw, 1)
p.write_text(s)
print("[ok] thor_tc05_mx8.cuh")
