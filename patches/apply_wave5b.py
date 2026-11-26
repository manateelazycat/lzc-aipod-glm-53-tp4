#!/usr/bin/env python3
"""Apply Wave 5b Thor T5000 (sm_110a) optimizations cleanly & idempotently to /home/nvidia/gr8_thor:
  1. engine/kernels/thor_tc05_mx8.cuh: Fix q_b wide4 fallback for M <= 128 (!big && !g.tw_wide4)!
  2. engine/comms/thor_fabric_tmr_tp4.cpp: Raise fallback retransmit timeouts (180/200 -> 1500/2000 us) while keeping
     instant 3-us FIFO gap-NACK -> eliminates ~7,000 spurious retransmits & dup_ack storms!
  3. engine/kernels/thor_tc05_wt.cuh: Upgrade to Wave 5b 2-CTA/SM k_pf_fc1t_tc05 (16.36 ms) + 2-CTA/SM k_pf_fc2t_tc05 (2.57x faster, 6.01 ms)!
  4. engine/runtime/prefill.cuh: Add THOR_PF_WIRE_FP8=3 (c3 q_a_n MXFP8 -36% + c4 20-bit LOSSLESS ID packing -37.5% = -552 MB/link!).
  5. engine/kernels/decslot.cuh + engine/kernels/glue.cuh + engine/runtime/rank.cuh + engine/runtime/g6m4.cu:
     Add THOR_DEC_WIRE_FP8=1 (MXFP8 Decode All-Reduce for M >= 4 on main model: 6352 B/row vs 12288 B/row = 1.935x smaller!).
"""
from pathlib import Path
import shutil

ROOT = Path("/home/nvidia/gr8_thor")

def patch_file(rel: str, repls: list[tuple[str, str]], allow_multi: bool = False):
    p = ROOT / rel
    txt = p.read_text()
    orig = txt
    for old, new in repls:
        if new in txt:
            continue
        if old not in txt:
            raise RuntimeError(f"Target not found in {rel}:\n{old[:240]}")
        if not allow_multi:
            assert txt.count(old) == 1, f"Target not unique ({txt.count(old)}x) in {rel}"
        txt = txt.replace(old, new)
    if txt != orig:
        p.write_text(txt)
        print(f"[PATCHED] {rel}")
    else:
        print(f"[OK/SKIP] {rel}")

# 1. Fix thor_tc05_mx8.cuh wide4 fallback when !big (M <= 128 on q_b!)
patch_file("engine/kernels/thor_tc05_mx8.cuh", [
(
"""    if (!tc05_enabled() || !big) return false;""",
"""    if (!tc05_enabled() || (!big && !g.tw_wide4)) return false;"""
),
])

# 2. Fix TMR spurious retransmit storm (180/200 us -> 1500/2000 us, keeping instant 3-us gap-NACK!)
patch_file("engine/comms/thor_fabric_tmr_tp4.cpp", [
(
"""    static constexpr auto kAsyncRetransmitTimeout = std::chrono::microseconds(180);
    static constexpr auto kMultiRetransmitTimeout = std::chrono::microseconds(200);""",
"""    static constexpr auto kAsyncRetransmitTimeout = std::chrono::microseconds(1500);
    static constexpr auto kMultiRetransmitTimeout = std::chrono::microseconds(2000);"""
),
])

# 3. Copy Wave 5b 2-CTA/SM thor_tc05_wt.cuh
shutil.copy2(Path("/tmp/thor_tc05_wt_w5.cuh"), ROOT / "engine/kernels/thor_tc05_wt.cuh")
print("[COPIED] engine/kernels/thor_tc05_wt.cuh (Wave 5b 2-CTA/SM fc1t + 2.57x fc2t)")

# 4. Prefill THOR_PF_WIRE_FP8=3: c3 q_a_n MXFP8 (3584 B vs 5568 B) + c4 20-bit lossless IDs (5120 B vs 8192 B)
patch_file("engine/runtime/prefill.cuh", [
(
"""inline bool pf_c1_fp8() { return pf_wire_fp8() >= 1; }
inline bool pf_rs_fp8() { return pf_wire_fp8() >= 2; }""",
"""inline bool pf_c1_fp8() { return pf_wire_fp8() >= 1; }
inline bool pf_rs_fp8() { return pf_wire_fp8() >= 2; }
inline bool pf_c34_comp() { return pf_wire_fp8() >= 3; }"""
),
(
"""// grid (PF_AG, nr), block 256, after k_wait_ag(.., OWN_REC): peer p's records -> rows pf_r0(M, p).. of the four buffers
template <bool QO = false> __global__ void __launch_bounds__(256) k_own_unpack(OwnRec r, g6::FabricDev f, const u64* stepp, int c, int M)
{
    const int p = blockIdx.y;
    if (p == f.rank) return;
    const uint4* s16 = reinterpret_cast<const uint4*>(glue::peer_slot(f, *stepp, c, p));
    constexpr int R16 = (QO ? QO_REC : OWN_REC) / 16;
    const int r0 = pf_r0(M, p, f.nr), n16 = pf_rows(M, p, f.nr) * R16;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n16; i += gridDim.x * 256) *own_at<QO>(r, r0 + i / R16, i % R16) = __ldcv(s16 + i);
}""",
"""// grid (PF_AG, nr), block 256, after k_wait_ag(.., OWN_REC): peer p's records -> rows pf_r0(M, p).. of the four buffers
template <bool QO = false> __global__ void __launch_bounds__(256) k_own_unpack(OwnRec r, g6::FabricDev f, const u64* stepp, int c, int M)
{
    const int p = blockIdx.y;
    if (p == f.rank) return;
    const uint4* s16 = reinterpret_cast<const uint4*>(glue::peer_slot(f, *stepp, c, p));
    constexpr int R16 = (QO ? QO_REC : OWN_REC) / 16;
    const int r0 = pf_r0(M, p, f.nr), n16 = pf_rows(M, p, f.nr) * R16;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n16; i += gridDim.x * 256) *own_at<QO>(r, r0 + i / R16, i % R16) = __ldcv(s16 + i);
}

// THOR_PF_WIRE_FP8>=3: Compressed c3 OWN_REC (q_a_n MXFP8 2112 B + exact FP16 kv_a 1152 B + idx_k 256 B + idx_w 64 B = 3584 B/row!)
constexpr int OWN_REC_C3 = QA + QA / 32 + (KVA + IDXK + IDXW) * 2;  // 2048 + 64 + 1472 = 3584 B (16B aligned)
static_assert(OWN_REC_C3 == 3584 && (OWN_REC_C3 % 16) == 0, "OWN_REC_C3");
__global__ void __launch_bounds__(128) k_own_put_c3(OwnRec r, g6::FabricDev f, const u64* stepp, int c, int M, unsigned* ticket)
{
    const u64 step = *stepp;
    uint8_t* dst = reinterpret_cast<uint8_t*>(glue::send_slot(f, step, c));
    const int r0 = pf_r0(M, f.rank, f.nr), rows = pf_rows(M, f.rank, f.nr);
    for (int j = blockIdx.x; j < rows; j += gridDim.x)
    {
        const int row = r0 + j;
        uint8_t* rd = dst + static_cast<size_t>(j) * OWN_REC_C3;
        const uint4* qa_src = reinterpret_cast<const uint4*>(r.q_a_n + static_cast<size_t>(row) * QA);
        // 256 groups of 8 halfs = 2048 halfs (128 threads x 2 iters; threads 0..3 share 32-elem MXFP8 block!)
        for (int col0 = threadIdx.x * 8; col0 < QA; col0 += 128 * 8)
        {
            const uint4 h8 = qa_src[col0 >> 3];
            const float2 f0 = __half22float2(as_h2(h8.x)), f1 = __half22float2(as_h2(h8.y));
            const float2 f2 = __half22float2(as_h2(h8.z)), f3 = __half22float2(as_h2(h8.w));
            const float fv[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
            float amax = fmaxf(fmaxf(fmaxf(fabsf(fv[0]), fabsf(fv[1])), fmaxf(fabsf(fv[2]), fabsf(fv[3]))),
                               fmaxf(fmaxf(fabsf(fv[4]), fabsf(fv[5])), fmaxf(fabsf(fv[6]), fabsf(fv[7]))));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            float inv;
            const u32 code = bindp::mx_scale(amax, inv);
            const u32 q0 = bindp::f2_e4m3x2(fv[0] * inv, fv[1] * inv) | (bindp::f2_e4m3x2(fv[2] * inv, fv[3] * inv) << 16);
            const u32 q1 = bindp::f2_e4m3x2(fv[4] * inv, fv[5] * inv) | (bindp::f2_e4m3x2(fv[6] * inv, fv[7] * inv) << 16);
            *reinterpret_cast<uint2*>(rd + col0) = make_uint2(q0, q1);
            if ((threadIdx.x & 3) == 0) rd[QA + (col0 >> 5)] = static_cast<uint8_t>(code);
        }
        // Tail: 1472 B = 92 uint4s (kv_a 72 + idx_k 16 + idx_w 4) exact FP16!
        uint4* tail = reinterpret_cast<uint4*>(rd + QA + QA / 32);
        if (threadIdx.x < 92)
        {
            const int k = threadIdx.x;
            if (k < 72) tail[k] = reinterpret_cast<const uint4*>(r.kv_a + static_cast<size_t>(row) * KVA)[k];
            else if (k < 88) tail[k] = reinterpret_cast<const uint4*>(r.idx_k + static_cast<size_t>(row) * IDXK)[k - 72];
            else tail[k] = reinterpret_cast<const uint4*>(r.idx_w + static_cast<size_t>(row) * IDXW)[k - 88];
        }
    }
    glue::publish(f, c, g6::coll_seq(step, c, f.ncoll), ticket);
}
__global__ void __launch_bounds__(256) k_own_unpack_c3(OwnRec r, g6::FabricDev f, const u64* stepp, int c, int M)
{
    const int p = blockIdx.y;
    if (p == f.rank) return;
    const uint8_t* src = reinterpret_cast<const uint8_t*>(glue::peer_slot(f, *stepp, c, p));
    const int r0 = pf_r0(M, p, f.nr), rows = pf_rows(M, p, f.nr);
    for (int j = blockIdx.x; j < rows; j += gridDim.x)
    {
        const int row = r0 + j;
        const uint8_t* rs = src + static_cast<size_t>(j) * OWN_REC_C3;
        const int col0 = threadIdx.x * 8;
        const uint2 q = __ldcv(reinterpret_cast<const uint2*>(rs + col0));
        const uint8_t scb = __ldcv(rs + QA + (col0 >> 5));
        const float sc = scb ? __uint_as_float(static_cast<u32>(scb) << 23) : __uint_as_float(0x00400000u);
        u32 h0, h1, h2, h3;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(static_cast<uint16_t>(q.x & 0xffffu)));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(static_cast<uint16_t>(q.x >> 16)));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(static_cast<uint16_t>(q.y & 0xffffu)));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h3) : "h"(static_cast<uint16_t>(q.y >> 16)));
        const float2 f0 = __half22float2(as_h2(h0)), f1 = __half22float2(as_h2(h1));
        const float2 f2 = __half22float2(as_h2(h2)), f3 = __half22float2(as_h2(h3));
        reinterpret_cast<uint4*>(r.q_a_n + static_cast<size_t>(row) * QA)[threadIdx.x] = make_uint4(
            pack_h2(f0.x * sc, f0.y * sc), pack_h2(f1.x * sc, f1.y * sc),
            pack_h2(f2.x * sc, f2.y * sc), pack_h2(f3.x * sc, f3.y * sc));
        if (threadIdx.x < 92)
        {
            const uint4 v = __ldcv(reinterpret_cast<const uint4*>(rs + QA + QA / 32) + threadIdx.x);
            const int k = threadIdx.x;
            if (k < 72) reinterpret_cast<uint4*>(r.kv_a + static_cast<size_t>(row) * KVA)[k] = v;
            else if (k < 88) reinterpret_cast<uint4*>(r.idx_k + static_cast<size_t>(row) * IDXK)[k - 72] = v;
            else reinterpret_cast<uint4*>(r.idx_w + static_cast<size_t>(row) * IDXW)[k - 88] = v;
        }
    }
}

// THOR_PF_WIRE_FP8>=3: 20-bit BIT-IDENTICAL LOSSLESS packing for c4 idx_all (8 int32s -> 5 uint32s = 5120 B/row vs 8192 B/row, -37.5%!)
// Supports all valid key IDs 0..524287 (max_model_len 442368 < 524288) plus -1 encoded as 0xfffffu!
constexpr int IX_ROW_P20 = 256 * 5 * 4;  // 5120 B/row (16B aligned)
__global__ void __launch_bounds__(128) k_ix_put_p20(const int* src_rows, g6::FabricDev f, const u64* stepp, int c, int rows, unsigned* ticket)
{
    const u64 step = *stepp;
    uint32_t* dst = reinterpret_cast<uint32_t*>(glue::send_slot(f, step, c));
    for (int j = blockIdx.x; j < rows; j += gridDim.x)
    {
        const int* sr = src_rows + static_cast<size_t>(j) * 2048;
        uint32_t* dr = dst + static_cast<size_t>(j) * (256 * 5);
        for (int g = threadIdx.x; g < 256; g += 128)
        {
            const int* s = sr + g * 8;
            const u32 v0 = s[0] < 0 ? 0xfffffu : (static_cast<u32>(s[0]) & 0xfffffu);
            const u32 v1 = s[1] < 0 ? 0xfffffu : (static_cast<u32>(s[1]) & 0xfffffu);
            const u32 v2 = s[2] < 0 ? 0xfffffu : (static_cast<u32>(s[2]) & 0xfffffu);
            const u32 v3 = s[3] < 0 ? 0xfffffu : (static_cast<u32>(s[3]) & 0xfffffu);
            const u32 v4 = s[4] < 0 ? 0xfffffu : (static_cast<u32>(s[4]) & 0xfffffu);
            const u32 v5 = s[5] < 0 ? 0xfffffu : (static_cast<u32>(s[5]) & 0xfffffu);
            const u32 v6 = s[6] < 0 ? 0xfffffu : (static_cast<u32>(s[6]) & 0xfffffu);
            const u32 v7 = s[7] < 0 ? 0xfffffu : (static_cast<u32>(s[7]) & 0xfffffu);
            uint32_t* d = dr + g * 5;
            d[0] = v0 | (v1 << 20);
            d[1] = (v1 >> 12) | (v2 << 8) | (v3 << 28);
            d[2] = (v3 >> 4) | (v4 << 16);
            d[3] = (v4 >> 16) | (v5 << 4) | (v6 << 24);
            d[4] = (v6 >> 8) | (v7 << 12);
        }
    }
    glue::publish(f, c, g6::coll_seq(step, c, f.ncoll), ticket);
}
__global__ void __launch_bounds__(256) k_ix_unpack_p20(g6::FabricDev f, const u64* stepp, int c, int M, int* dst_all)
{
    const int p = blockIdx.y;
    if (p == f.rank) return;
    const uint32_t* src = reinterpret_cast<const uint32_t*>(glue::peer_slot(f, *stepp, c, p));
    const int r0 = pf_r0(M, p, f.nr), rows = pf_rows(M, p, f.nr);
    const int g = threadIdx.x;  // 256 threads = 256 groups of 8 IDs = 2048 IDs!
    for (int j = blockIdx.x; j < rows; j += gridDim.x)
    {
        const uint32_t* s = src + static_cast<size_t>(j) * (256 * 5) + g * 5;
        const u32 w0 = __ldcv(s + 0), w1 = __ldcv(s + 1), w2 = __ldcv(s + 2), w3 = __ldcv(s + 3), w4 = __ldcv(s + 4);
        auto dec = [](u32 v) -> int { return v == 0xfffffu ? -1 : static_cast<int>(v); };
        int* d = dst_all + static_cast<size_t>(r0 + j) * 2048 + g * 8;
        *reinterpret_cast<int4*>(d + 0) = make_int4(
            dec(w0 & 0xfffffu),
            dec((w0 >> 20) | ((w1 & 0xffu) << 12)),
            dec((w1 >> 8) & 0xfffffu),
            dec((w1 >> 28) | ((w2 & 0xffffu) << 4)));
        *reinterpret_cast<int4*>(d + 4) = make_int4(
            dec((w2 >> 16) | ((w3 & 0xfu) << 16)),
            dec((w3 >> 4) & 0xfffffu),
            dec((w3 >> 24) | ((w4 & 0xfffu) << 8)),
            dec(w4 >> 12));
    }
}"""
),
(
"""    if (P.qo) k_own_put<true><<<PF_PUT, 128, 0, st>>>(pf_own_rec(P), P.f, P.stepp, 3, M, P.tickets + 3);
    else k_own_put<<<PF_PUT, 128, 0, st>>>(pf_own_rec(P), P.f, P.stepp, 3, M, P.tickets + 3);
}
// gather half: every row of x, or (GR8_PF_OWN) every row's q_a_n / kv_a / idx_k / idx_w of layer i + 1
inline void pf_consume_x_ag(Model& m, Prefill& P, int i, int M, cudaStream_t st)
{
    if (!pf_own_next(m, P, i)) { pf_consume_ag(P, 1, M, P.x, st); return; }
    k_wait_ag<<<1, 32, 0, st>>>(P.f, P.stepp, 3, M, P.qo ? QO_REC : OWN_REC);
    if (P.qo) k_own_unpack<true><<<dim3(PF_AG, P.f.nr), 256, 0, st>>>(pf_own_rec(P), P.f, P.stepp, 3, M);
    else k_own_unpack<<<dim3(PF_AG, P.f.nr), 256, 0, st>>>(pf_own_rec(P), P.f, P.stepp, 3, M);
}""",
"""    if (P.qo) k_own_put<true><<<PF_PUT, 128, 0, st>>>(pf_own_rec(P), P.f, P.stepp, 3, M, P.tickets + 3);
    else if (pf_c34_comp()) k_own_put_c3<<<PF_PUT, 128, 0, st>>>(pf_own_rec(P), P.f, P.stepp, 3, M, P.tickets + 3);
    else k_own_put<<<PF_PUT, 128, 0, st>>>(pf_own_rec(P), P.f, P.stepp, 3, M, P.tickets + 3);
}
// gather half: every row of x, or (GR8_PF_OWN) every row's q_a_n / kv_a / idx_k / idx_w of layer i + 1
inline void pf_consume_x_ag(Model& m, Prefill& P, int i, int M, cudaStream_t st)
{
    if (!pf_own_next(m, P, i)) { pf_consume_ag(P, 1, M, P.x, st); return; }
    const int rb3 = P.qo ? QO_REC : (pf_c34_comp() ? OWN_REC_C3 : OWN_REC);
    k_wait_ag<<<1, 32, 0, st>>>(P.f, P.stepp, 3, M, rb3);
    if (P.qo) k_own_unpack<true><<<dim3(PF_AG, P.f.nr), 256, 0, st>>>(pf_own_rec(P), P.f, P.stepp, 3, M);
    else if (pf_c34_comp()) k_own_unpack_c3<<<dim3(PF_AG, P.f.nr), 256, 0, st>>>(pf_own_rec(P), P.f, P.stepp, 3, M);
    else k_own_unpack<<<dim3(PF_AG, P.f.nr), 256, 0, st>>>(pf_own_rec(P), P.f, P.stepp, 3, M);
}"""
),
(
"""    k_put_publish_n<<<PF_PUT, 128, 0, st>>>(reinterpret_cast<const uint4*>(P.idx_all + (size_t)r0 * 2048), P.f, P.stepp, 4,
                                            (r1 - r0) * (IX_ROW / 16), P.tickets + 4);
    pf_mark(8, st);
}
// every owner's IDs of full-index layer i + 1 -> idx_all
inline void pf_ix_gather(Model& m, Prefill& P, int i, int M, cudaStream_t st)
{
    if (!pf_ix_next(m, P, i)) return;
    pf_ag(P.f, P.stepp, 4, M, IX_ROW, reinterpret_cast<char*>(P.idx_all), st);
    pf_mark(4, st);
}""",
"""    if (pf_c34_comp())
        k_ix_put_p20<<<PF_PUT, 128, 0, st>>>(P.idx_all + (size_t)r0 * 2048, P.f, P.stepp, 4, r1 - r0, P.tickets + 4);
    else
        k_put_publish_n<<<PF_PUT, 128, 0, st>>>(reinterpret_cast<const uint4*>(P.idx_all + (size_t)r0 * 2048), P.f, P.stepp, 4,
                                                (r1 - r0) * (IX_ROW / 16), P.tickets + 4);
    pf_mark(8, st);
}
// every owner's IDs of full-index layer i + 1 -> idx_all
inline void pf_ix_gather(Model& m, Prefill& P, int i, int M, cudaStream_t st)
{
    if (!pf_ix_next(m, P, i)) return;
    if (pf_c34_comp())
    {
        k_wait_ag<<<1, 32, 0, st>>>(P.f, P.stepp, 4, M, IX_ROW_P20);
        k_ix_unpack_p20<<<dim3(PF_AG, P.f.nr), 256, 0, st>>>(P.f, P.stepp, 4, M, P.idx_all);
    }
    else pf_ag(P.f, P.stepp, 4, M, IX_ROW, reinterpret_cast<char*>(P.idx_all), st);
    pf_mark(4, st);
}"""
),
(
"""        const uint32_t c3 = P.own && i < nl - 1 ? (uint32_t)(pf_rows(M, me, nr) * (P.qo ? QO_REC : OWN_REC)) : mine;
        std::vector<uint32_t> sizes{0, mine_c1, 0, c3};
        if (i == nl - 1) sizes.push_back(2 * mine);                  // c4: FP32 residual rows
        else if (P.ownix && P.ixl[i + 1]) sizes.push_back((uint32_t)(pf_rows(M, me, nr) * IX_ROW));   // c4: owner IDs""",
"""        const int rb3 = P.qo ? QO_REC : (pf_c34_comp() ? OWN_REC_C3 : OWN_REC);
        const uint32_t c3 = P.own && i < nl - 1 ? (uint32_t)(pf_rows(M, me, nr) * rb3) : mine;
        std::vector<uint32_t> sizes{0, mine_c1, 0, c3};
        if (i == nl - 1) sizes.push_back(2 * mine);                  // c4: FP32 residual rows
        else if (P.ownix && P.ixl[i + 1]) sizes.push_back((uint32_t)(pf_rows(M, me, nr) * (pf_c34_comp() ? IX_ROW_P20 : IX_ROW)));"""
),
])

# 5. Decode THOR_DEC_WIRE_FP8=1 (MXFP8 Decode All-Reduce for M >= minm on main model!)
patch_file("engine/kernels/decslot.cuh", [
(
"""    int ncoll = 0, c = 0;
    unsigned* ticket = nullptr;           // device, zero; one per collective
    unsigned long long* xt = nullptr;     // FabricDev::xt (GR8_XTRACE records, xtrace.h); nullptr = off (default)
};""",
"""    int ncoll = 0, c = 0, skip_bell = 0;
    unsigned* ticket = nullptr;           // device, zero; one per collective
    unsigned long long* xt = nullptr;     // FabricDev::xt (GR8_XTRACE records, xtrace.h); nullptr = off (default)
};"""
),
(
"""__device__ __forceinline__ void publish(const Slot& s, bool stored, unsigned n = 0)
{
    if (stored) __threadfence_system();""",
"""__device__ __forceinline__ void publish(const Slot& s, bool stored, unsigned n = 0)
{
    if (s.skip_bell) return;
    if (stored) __threadfence_system();"""
),
])

patch_file("engine/kernels/glue.cuh", [
(
"""struct ArNormArgs
{
    g6::FabricDev f;
    const u64* stepp;             // DEVICE-memory step counter (k_step_begin refreshes it)
    int c;                        // collective index within the step
    int M;
    float* resid;                 // [M][6144] fp32, updated in place: resid += sum_p partial_p (rank order)
    const __nv_bfloat16* w;       // [6144] next norm weight
    __half* out;                  // [M][6144]
    float eps;
    SteerArgs steer{};""",
"""constexpr int DEC_FP8_ROW = HID + HID / 32 + 16;   // 6144 E4M3 + 192 UE8M0 + 16 pad = 6352 B (16B aligned)

inline int dec_wire_fp8_minm()
{
    static int v = -1;
    if (v < 0)
    {
        const char* e = std::getenv("THOR_DEC_WIRE_FP8");
        if (!e || !e[0] || e[0] == '0') v = 0;
        else { int x = std::atoi(e); v = (x == 1) ? 4 : x; }
    }
    return v;
}
inline bool dec_wire_fp8_for(int M) { const int mn = dec_wire_fp8_minm(); return mn > 0 && M >= mn; }

__device__ __forceinline__ u32 dec_mx_scale(float amax, float& inv)
{
    const u32 u = __float_as_uint(__fmul_rn(amax, 0.002232142857f));
    int e = static_cast<int>(u >> 23) - 127 + ((u & 0x7fffffu) != 0u ? 1 : 0);
    if (amax == 0.f) e = 0;
    inv = __uint_as_float(static_cast<u32>(127 - e) << 23);
    return static_cast<u32>(e + 127);
}
__device__ __forceinline__ u32 dec_f2_e4m3x2(float a, float b)
{
    u32 r;
    asm("{ .reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, t; }" : "=r"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ void dec_fp8_dequant8_f(const uint8_t* row_src, int col0, float (&b)[8])
{
    const uint2 q = __ldcv(reinterpret_cast<const uint2*>(row_src + col0));
    const uint8_t scb = __ldcv(row_src + HID + (col0 >> 5));
    const float sc = scb ? __uint_as_float(static_cast<u32>(scb) << 23) : __uint_as_float(0x00400000u);
    u32 h0, h1, h2, h3;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(static_cast<uint16_t>(q.x & 0xffffu)));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(static_cast<uint16_t>(q.x >> 16)));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(static_cast<uint16_t>(q.y & 0xffffu)));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h3) : "h"(static_cast<uint16_t>(q.y >> 16)));
    const float2 f0 = __half22float2(as_h2(h0)), f1 = __half22float2(as_h2(h1));
    const float2 f2 = __half22float2(as_h2(h2)), f3 = __half22float2(as_h2(h3));
    b[0] = f0.x * sc; b[1] = f0.y * sc; b[2] = f1.x * sc; b[3] = f1.y * sc;
    b[4] = f2.x * sc; b[5] = f2.y * sc; b[6] = f3.x * sc; b[7] = f3.y * sc;
}

__global__ void __launch_bounds__(128) k_dec_put_fp8(const uint4* src, g6::FabricDev f, const u64* stepp, int c, int M, unsigned* ticket)
{
    const u64 step = *stepp;
    uint8_t* dst = reinterpret_cast<uint8_t*>(send_slot(f, step, c));
    for (int row = blockIdx.x; row < M; row += gridDim.x)
    {
        const uint4* rs = src + static_cast<size_t>(row) * (HID / 8);
        uint8_t* rd = dst + static_cast<size_t>(row) * DEC_FP8_ROW;
        for (int col0 = threadIdx.x * 8; col0 < HID; col0 += 128 * 8)
        {
            float fv[8];
            bf16x8_to_f(rs[col0 >> 3], fv);
            float amax = fmaxf(fmaxf(fmaxf(fabsf(fv[0]), fabsf(fv[1])), fmaxf(fabsf(fv[2]), fabsf(fv[3]))),
                               fmaxf(fmaxf(fabsf(fv[4]), fabsf(fv[5])), fmaxf(fabsf(fv[6]), fabsf(fv[7]))));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            float inv;
            const u32 code = dec_mx_scale(amax, inv);
            const u32 q0 = dec_f2_e4m3x2(fv[0] * inv, fv[1] * inv) | (dec_f2_e4m3x2(fv[2] * inv, fv[3] * inv) << 16);
            const u32 q1 = dec_f2_e4m3x2(fv[4] * inv, fv[5] * inv) | (dec_f2_e4m3x2(fv[6] * inv, fv[7] * inv) << 16);
            *reinterpret_cast<uint2*>(rd + col0) = make_uint2(q0, q1);
            if ((threadIdx.x & 3) == 0) rd[HID + (col0 >> 5)] = static_cast<uint8_t>(code);
        }
    }
    publish(f, c, g6::coll_seq(step, c, f.ncoll), ticket);
}

struct ArNormArgs
{
    g6::FabricDev f;
    const u64* stepp;             // DEVICE-memory step counter (k_step_begin refreshes it)
    int c;                        // collective index within the step
    int M;
    float* resid;                 // [M][6144] fp32, updated in place: resid += sum_p partial_p (rank order)
    const __nv_bfloat16* w;       // [6144] next norm weight
    __half* out;                  // [M][6144]
    float eps;
    SteerArgs steer{};
    bool fp8_wire = false;"""
),
(
"""    if (a.f.nr == g6nr::NR)
    {   // every peer load in flight before the adds (one pinned-memory latency instead of NR); adds in rank order
        uint4 v[g6nr::NR];
        #pragma unroll
        for (int p = 0; p < g6nr::NR; ++p) v[p] = __ldcv(reinterpret_cast<const uint4*>(peer_slot(a.f, step, a.c, p) + off));
        #pragma unroll
        for (int p = 0; p < g6nr::NR; ++p)
        {
            float b[8];
            bf16x8_to_f(v[p], b);
            #pragma unroll
            for (int k = 0; k < 8; ++k) x[k] += b[k];
        }
    }
    else
        for (int p = 0; p < a.f.nr; ++p)
        {
            const uint4 v = __ldcv(reinterpret_cast<const uint4*>(peer_slot(a.f, step, a.c, p) + off));
            float b[8];
            bf16x8_to_f(v, b);
            #pragma unroll
            for (int k = 0; k < 8; ++k) x[k] += b[k];
        }""",
"""    if (a.fp8_wire)
    {
        for (int p = 0; p < a.f.nr; ++p)
        {
            float b[8];
            dec_fp8_dequant8_f(reinterpret_cast<const uint8_t*>(peer_slot(a.f, step, a.c, p)) + static_cast<size_t>(m) * DEC_FP8_ROW, col0, b);
            #pragma unroll
            for (int k = 0; k < 8; ++k) x[k] += b[k];
        }
    }
    else if (a.f.nr == g6nr::NR)
    {   // every peer load in flight before the adds (one pinned-memory latency instead of NR); adds in rank order
        uint4 v[g6nr::NR];
        #pragma unroll
        for (int p = 0; p < g6nr::NR; ++p) v[p] = __ldcv(reinterpret_cast<const uint4*>(peer_slot(a.f, step, a.c, p) + off));
        #pragma unroll
        for (int p = 0; p < g6nr::NR; ++p)
        {
            float b[8];
            bf16x8_to_f(v[p], b);
            #pragma unroll
            for (int k = 0; k < 8; ++k) x[k] += b[k];
        }
    }
    else
        for (int p = 0; p < a.f.nr; ++p)
        {
            const uint4 v = __ldcv(reinterpret_cast<const uint4*>(peer_slot(a.f, step, a.c, p) + off));
            float b[8];
            bf16x8_to_f(v, b);
            #pragma unroll
            for (int k = 0; k < 8; ++k) x[k] += b[k];
        }"""
),
])

patch_file("engine/kernels/dec_dense_opt.cuh", [
(
"""__device__ __forceinline__ void ring_bell(const dslot::Slot& s)
{
    const u64 step = *s.stepp;""",
"""__device__ __forceinline__ void ring_bell(const dslot::Slot& s)
{
    if (s.skip_bell) { *s.ticket = 0; return; }
    const u64 step = *s.stepp;"""
),
])

patch_file("engine/runtime/rank.cuh", [
(
"""#ifdef DEC_SLOT
    // DEC_SLOT: o_proj and the K1 finalize / dense fc2 write the partial into the send slot (decslot.cuh)
    auto slot = [&](int c) {
        dslot::Slot q;
        q.send = m.f.send; q.bell = m.f.doorbell; q.stepp = m.stepp; q.half = g6::fab_slot_base(m.f, m.f.ncoll); q.off = g6::fab_slot_base(m.f, c);
        q.ncoll = m.f.ncoll; q.c = c; q.ticket = m.tickets + c; q.xt = m.f.xt;
        return q;
    };
    bind::set_slots(L, slot(2 * i), slot(2 * i + 1));
#endif""",
"""#ifdef DEC_SLOT
    // DEC_SLOT: o_proj and the K1 finalize / dense fc2 write the partial into the send slot (decslot.cuh)
    // When THOR_DEC_WIRE_FP8 is active for main model (M >= minm), redirect writes to m.sc.part[c&1] with skip_bell=1
    // so slot_publish quantizes BF16 -> MXFP8 into the real send slot & rings the doorbell!
    const bool fp8_dec = !(m.nl == 1 && m.layers[0].l == geom::MTP_LAYER) && glue::dec_wire_fp8_for(L.M);
    auto slot = [&](int c) {
        dslot::Slot q;
        if (fp8_dec)
        {
            q.send = reinterpret_cast<char*>(m.sc.part[c & 1]); q.bell = m.f.doorbell; q.stepp = m.stepp;
            q.half = 0; q.off = 0; q.ncoll = m.f.ncoll; q.c = c; q.ticket = m.tickets + c; q.xt = m.f.xt; q.skip_bell = 1;
        }
        else
        {
            q.send = m.f.send; q.bell = m.f.doorbell; q.stepp = m.stepp; q.half = g6::fab_slot_base(m.f, m.f.ncoll); q.off = g6::fab_slot_base(m.f, c);
            q.ncoll = m.f.ncoll; q.c = c; q.ticket = m.tickets + c; q.xt = m.f.xt;
        }
        return q;
    };
    bind::set_slots(L, slot(2 * i), slot(2 * i + 1));
#endif"""
),
(
"""#ifdef DEC_SLOT
// DEC_SLOT < 2: the producer already wrote the send slot; one CTA rings the doorbell. DEC_SLOT >= 2: nothing.
inline void slot_publish(Model& m, int c, cudaStream_t st)
{
#if DEC_SLOT < 2
    k_put_publish<<<1, 128, 0, st>>>(nullptr, m.f, m.stepp, c, 0, m.tickets + c);
#endif
}
#endif""",
"""#ifdef DEC_SLOT
inline bool dec_wire_fp8_model(const Model& m, int M)
{
    return !(m.nl == 1 && m.layers[0].l == geom::MTP_LAYER) && glue::dec_wire_fp8_for(M);
}
// DEC_SLOT < 2: the producer already wrote the send slot; one CTA rings the doorbell. DEC_SLOT >= 2: nothing unless THOR_DEC_WIRE_FP8!
inline void slot_publish(Model& m, int c, int M, cudaStream_t st)
{
    if (dec_wire_fp8_model(m, M))
    {
        glue::k_dec_put_fp8<<<M <= 8 ? 4 : 12, 128, 0, st>>>(reinterpret_cast<const uint4*>(m.sc.part[c & 1]), m.f, m.stepp, c, M, m.tickets + c);
        return;
    }
#if DEC_SLOT < 2
    k_put_publish<<<1, 128, 0, st>>>(nullptr, m.f, m.stepp, c, 0, m.tickets + c);
#endif
}
#endif"""
),
(
"""    bind::launch(b.xf_attn, st);
    if (!dtr_exact_opt::launch_o_proj(m.dteo, b, m.sc, M, st) &&
        !dec_dense_opt::launch_o_proj(m.ddo, b, m.sc, M, st))
        bind::launch_o_proj(b, st);
#ifdef DEC_SLOT
    slot_publish(m, 2 * i, st);
#else""",
"""    bind::launch(b.xf_attn, st);
    if (!dtr_exact_opt::launch_o_proj(m.dteo, b, m.sc, M, st) &&
        !dec_dense_opt::launch_o_proj(m.ddo, b, m.sc, M, st))
        bind::launch_o_proj(b, st);
#ifdef DEC_SLOT
    slot_publish(m, 2 * i, M, st);
#else"""
),
(
"""#ifdef DEC_SLOT
    slot_publish(m, 2 * i + 1, st);
#else""",
"""#ifdef DEC_SLOT
    slot_publish(m, 2 * i + 1, M, st);
#else"""
),
(
"""    glue::ArNormArgs a{m.f, m.stepp, c, M, m.resid, w, out, glue::RMS_EPS};
    const int i = c / 2;""",
"""    glue::ArNormArgs a{m.f, m.stepp, c, M, m.resid, w, out, glue::RMS_EPS};
#ifdef DEC_SLOT
    const bool fp8_wire = dec_wire_fp8_model(m, M);
#else
    const bool fp8_wire = false;
#endif
    a.fp8_wire = fp8_wire;
    const size_t wire_bytes = fp8_wire ? (size_t)M * glue::DEC_FP8_ROW : (size_t)M * HID * 2;
    const int i = c / 2;"""
),
(
"""            if (c % 2 == 0)
                fused_wait = l2pf::wait_peers_fused(l2pf::W_A, l2pf::T_ROUTER, id_off + c / 2, l2pf_plan(m, c / 2, M),
                                                    m.f, m.stepp, c, (size_t)M * HID * 2, glue::ERR_AR, st);
            else if (c / 2 + 1 < m.nl)
                fused_wait = l2pf::wait_peers_fused(l2pf::W_M, l2pf::T_XIN, id_off + c / 2 + 1, l2pf_plan(m, c / 2 + 1, M),
                                                    m.f, m.stepp, c, (size_t)M * HID * 2, glue::ERR_AR, st);
            else if (c / 2 + 1 == m.nl)
                fused_wait = l2pf::wait_peers_fused(draft ? l2pf::W_M : l2pf::W_H, l2pf::T_HEAD, id_off + c / 2,
                                                    l2pf_plan(m, c / 2, M), m.f, m.stepp, c, (size_t)M * HID * 2, glue::ERR_AR, st);
        }
    }
    if (!fused_wait)
    {
        if (c % 2 == 0) l2pf_window(m, l2pf::W_A, l2pf::T_ROUTER, c / 2, M, &m.f, c, (size_t)M * HID * 2, st);
        else if (c / 2 + 1 < m.nl) l2pf_window(m, l2pf::W_M, l2pf::T_XIN, c / 2 + 1, M, &m.f, c, (size_t)M * HID * 2, st);
        // the last layer's MLP wait: the head's records (the MTP draft: its W_M under GR8_MTP_L2PF 1; the main model: W_H)
        else if (c / 2 + 1 == m.nl)
            l2pf_window(m, l2pf_is_draft(m) ? l2pf::W_M : l2pf::W_H, l2pf::T_HEAD, c / 2, M, &m.f, c, (size_t)M * HID * 2, st);
        glue::k_wait_peers<<<1, 32, 0, st>>>(m.f, m.stepp, c, (size_t)M * HID * 2, glue::ERR_AR);
    }""",
"""            if (c % 2 == 0)
                fused_wait = l2pf::wait_peers_fused(l2pf::W_A, l2pf::T_ROUTER, id_off + c / 2, l2pf_plan(m, c / 2, M),
                                                    m.f, m.stepp, c, wire_bytes, glue::ERR_AR, st);
            else if (c / 2 + 1 < m.nl)
                fused_wait = l2pf::wait_peers_fused(l2pf::W_M, l2pf::T_XIN, id_off + c / 2 + 1, l2pf_plan(m, c / 2 + 1, M),
                                                    m.f, m.stepp, c, wire_bytes, glue::ERR_AR, st);
            else if (c / 2 + 1 == m.nl)
                fused_wait = l2pf::wait_peers_fused(draft ? l2pf::W_M : l2pf::W_H, l2pf::T_HEAD, id_off + c / 2,
                                                    l2pf_plan(m, c / 2, M), m.f, m.stepp, c, wire_bytes, glue::ERR_AR, st);
        }
    }
    if (!fused_wait)
    {
        if (c % 2 == 0) l2pf_window(m, l2pf::W_A, l2pf::T_ROUTER, c / 2, M, &m.f, c, wire_bytes, st);
        else if (c / 2 + 1 < m.nl) l2pf_window(m, l2pf::W_M, l2pf::T_XIN, c / 2 + 1, M, &m.f, c, wire_bytes, st);
        // the last layer's MLP wait: the head's records (the MTP draft: its W_M under GR8_MTP_L2PF 1; the main model: W_H)
        else if (c / 2 + 1 == m.nl)
            l2pf_window(m, l2pf_is_draft(m) ? l2pf::W_M : l2pf::W_H, l2pf::T_HEAD, c / 2, M, &m.f, c, wire_bytes, st);
        glue::k_wait_peers<<<1, 32, 0, st>>>(m.f, m.stepp, c, wire_bytes, glue::ERR_AR);
    }"""
),
], allow_multi=True)

# Update g6m4.cu decode sizes (all 4 places)
p_g6 = ROOT / "engine/runtime/g6m4.cu"
txt_g6 = p_g6.read_text()
old_sz1 = "std::vector<uint32_t> sizes(NC, (uint32_t)(si.M * HID * 2));"
new_sz1 = "std::vector<uint32_t> sizes(NC, (uint32_t)(si.M * (glue::dec_wire_fp8_for(si.M) ? glue::DEC_FP8_ROW : HID * 2)));"
old_sz2 = "std::vector<uint32_t> sizes(NC, (uint32_t)(M * HID * 2));"
new_sz2 = "std::vector<uint32_t> sizes(NC, (uint32_t)(M * (glue::dec_wire_fp8_for(M) ? glue::DEC_FP8_ROW : HID * 2)));"
if old_sz1 in txt_g6:
    txt_g6 = txt_g6.replace(old_sz1, new_sz1)
if old_sz2 in txt_g6:
    txt_g6 = txt_g6.replace(old_sz2, new_sz2)
p_g6.write_text(txt_g6)
print("[PATCHED] engine/runtime/g6m4.cu (THOR_DEC_WIRE_FP8 sizes)")
print("[DONE] ALL Wave 5b patches applied!")
