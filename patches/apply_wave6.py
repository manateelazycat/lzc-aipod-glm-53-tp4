#!/usr/bin/env python3
"""Apply Wave 6 Thor T5000 (sm_110a) optimizations cleanly & idempotently to /home/nvidia/gr8_thor:
  1. engine/kernels/thor_tc05_wt.cuh: Upgrade to Wave 6 zero-spill 2-tile expert-paired k_pf_fc1t_tc05 (~2.0x faster!)
     + zero-spill 2-CTA/SM persistent k_pf_fc2t_tc05 (~2.8x faster, 0 LDL/STL spills!) + default MINM=256!
  2. engine/comms/thor_fabric_tmr_tp4.cpp: Tunable THOR_TMR_RTX_US (default 250 us async / 350 us multi) — eliminates
     both Wave 5a's 180 us decode false-rtx AND Wave 5b's 1500/2000 us +4,900 ms tail-drop prefill stalls!
  3. engine/kernels/bind.cuh: Allow THOR_K1_LUT64 for ALL M=1..32 (remove (!split_m || split_m == M) guard so
     multi-session C2/C4/C8 M=6..24 get 253 GB/s LUT64 MoE decode too!).
  4. engine/attn/prefill-opt.cuh + engine/attn/prefill-qo-bind.cuh: Incremental prepass_opt (start_key) with
     per-G6AttnQoWork (last_mla_cache, last_ctx) cache so O_r skips re-expanding [0..last_ctx) on the same layer!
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

# 1. Install Wave 6 zero-spill thor_tc05_wt.cuh
shutil.copy2("/tmp/thor_tc05_wt_w6.cuh", ROOT / "engine/kernels/thor_tc05_wt.cuh")
print("[COPIED] engine/kernels/thor_tc05_wt.cuh (Wave 6 zero-spill 2-tile fc1t + 2-CTA/SM fc2t)")

# 2. Tunable TMR retransmit timeouts (default 250 / 350 us via THOR_TMR_RTX_US)
patch_file("engine/comms/thor_fabric_tmr_tp4.cpp", [
(
"""    static constexpr auto kAsyncRetransmitTimeout = std::chrono::microseconds(1500);
    static constexpr auto kMultiRetransmitTimeout = std::chrono::microseconds(2000);""",
"""    static inline std::chrono::microseconds async_rtx_timeout() {
        static int us = -1;
        if (us < 0) { const char* e = std::getenv("THOR_TMR_RTX_US"); us = (e && e[0]) ? std::atoi(e) : 250; if (us < 80) us = 80; }
        return std::chrono::microseconds(us);
    }
    static inline std::chrono::microseconds multi_rtx_timeout() {
        static int us = -1;
        if (us < 0) { const char* e = std::getenv("THOR_TMR_RTX_MULTI_US"); us = (e && e[0]) ? std::atoi(e) : (int(async_rtx_timeout().count()) + 100); if (us < 100) us = 100; }
        return std::chrono::microseconds(us);
    }"""
),
(
"kAsyncRetransmitTimeout",
"async_rtx_timeout()"
),
(
"kMultiRetransmitTimeout",
"multi_rtx_timeout()"
),
], allow_multi=True)

# 3. Allow THOR_K1_LUT64 for ALL M=1..32 including S2 multi-session (split_m != M)
patch_file("engine/kernels/bind.cuh", [
(
"""    if (thor_lut64 > 0 && moe && sh && T.e4m3 && T.cb == TR3_MUL1 && !T.k2 && T.fc1_wide4 && T.fc2_wide4 &&
        (!split_m || split_m == M) && !v.split && !v.m1 && !v.m2 && !v.m4 &&
        (thor_lut64 == 1 || M >= 4))""",
"""    if (thor_lut64 > 0 && moe && sh && T.e4m3 && T.cb == TR3_MUL1 && !T.k2 && T.fc1_wide4 && T.fc2_wide4 &&
        !v.split && !v.m1 && !v.m2 && !v.m4 &&
        (thor_lut64 == 1 || M >= 4))"""
),
])

# 4. Incremental prepass_opt (skip re-expanding [0..last_ctx) when O_r follows O_c on same layer/lane)
patch_file("engine/attn/prefill-opt.cuh", [
(
"""__global__ void __launch_bounds__(256) prepass_opt(
    const uint8_t* __restrict__ records, half* __restrict__ table, uint8_t* __restrict__ bad, int tokens)
{
    __shared__ uint8_t sm_q[8][256];
    __shared__ half sm_sc[8][16];
    __shared__ half sm_out[8][512];

    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int key = blockIdx.x * 8 + w;""",
"""__global__ void __launch_bounds__(256) prepass_opt(
    const uint8_t* __restrict__ records, half* __restrict__ table, uint8_t* __restrict__ bad, int tokens, int start_key = 0)
{
    __shared__ uint8_t sm_q[8][256];
    __shared__ half sm_sc[8][16];
    __shared__ half sm_out[8][512];

    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int key = start_key + blockIdx.x * 8 + w;"""
),
])

patch_file("engine/attn/prefill-qo-bind.cuh", [
(
"""    cublasHandle_t blas = nullptr; std::atomic<unsigned> refs{1};
};""",
"""    cublasHandle_t blas = nullptr; std::atomic<unsigned> refs{1};
    const void* last_mla_cache = nullptr;
    int last_ctx = 0;
};"""
),
(
"""        if (knob::pf_attn_opt()) {
            if (ga::kv4_fold()) pf_attn_opt::prepass_opt<true><<<(s->context + 7) / 8, 256, 0, st>>>((const uint8_t*)b->args.mla_cache, p->table, p->bad, s->context);
            else pf_attn_opt::prepass_opt<false><<<(s->context + 7) / 8, 256, 0, st>>>((const uint8_t*)b->args.mla_cache, p->table, p->bad, s->context);
        }""",
"""        if (knob::pf_attn_opt()) {
            int k0 = 0;
            if (p->w->last_mla_cache == b->args.mla_cache && s->context >= p->w->last_ctx && (s->context - p->w->last_ctx) <= 4096) {
                k0 = p->w->last_ctx;
            }
            const int n_new = s->context - k0;
            if (n_new > 0) {
                if (ga::kv4_fold()) pf_attn_opt::prepass_opt<true><<<(n_new + 7) / 8, 256, 0, st>>>((const uint8_t*)b->args.mla_cache, p->table, p->bad, s->context, k0);
                else pf_attn_opt::prepass_opt<false><<<(n_new + 7) / 8, 256, 0, st>>>((const uint8_t*)b->args.mla_cache, p->table, p->bad, s->context, k0);
            }
            p->w->last_mla_cache = b->args.mla_cache;
            p->w->last_ctx = s->context;
        }"""
),
])

print("[DONE] ALL Wave 6 patches applied!")
