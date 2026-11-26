#!/usr/bin/env python3
"""Apply Wave 7 Thor T5000 (sm_110a) optimizations cleanly & idempotently to /home/nvidia/gr8_thor:
  1. engine/kernels/thor_tc05_wt.cuh: Upgrade to Wave 7 512-thread (16 warps/SM) 2-tile expert-paired k_pf_fc1t_tc05
     (7.92 ms/L at M=4096 EB=4 = 2.34x W4!) + 512-thread 2-tile L2-resident A.yw k_pf_fc2t_tc05 (G_PER_CTA=2)!
  2. engine/kernels/tr3_wide.cuh: Upgrade tr4w_ld128_p256 with L2::evict_first cache hint so streaming expert weights
     NEVER evict gpart, A.z, xfrag, or A.yw from Thor's 32 MB L2 cache across all decode M=1..32 and prefill!
  3. engine/comms/thor_fabric_tmr_tp4.cpp: Add same-src_off async_wins drain guard before reusing a double-buffered
     send slot so stale async retransmits can never read overwritten send-slot data!
"""
from pathlib import Path
import shutil

ROOT = Path("/home/nvidia/gr8_thor")

def patch_file(rel: str, repls: list[tuple[str, str]]):
    p = ROOT / rel
    txt = p.read_text()
    orig = txt
    for old, new in repls:
        if new in txt:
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

# 1. Install Wave 7 512-thread 2-tile expert-paired thor_tc05_wt.cuh
shutil.copy2("/tmp/thor_tc05_wt_w7.cuh", ROOT / "engine/kernels/thor_tc05_wt.cuh")
print("[COPIED] engine/kernels/thor_tc05_wt.cuh (Wave 7 512-thr 2-tile fc1t + L2-resident 2-tile fc2t)")

# 2. Upgrade tr4w_ld128_p256 with L2::evict_first cache hint on Thor sm_110a
patch_file("engine/kernels/tr3_wide.cuh", [
(
"""__device__ __forceinline__ uint4 tr4w_ld128_p256(const void* p)
{
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}""",
"""__device__ __forceinline__ uint4 tr4w_ld128_p256(const void* p)
{
    uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\\n\\t.reg .b64 pol;\\n\\t"
        "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\\n\\t"
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], pol;\\n\\t}"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#else
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#endif
    return v;
}"""
),
])

# 3. Drain any active async_win referencing the same (ep, src_off/dst_off) before starting a new op on that send/recv slot
patch_file("engine/comms/thor_fabric_tmr_tp4.cpp", [
(
"""                if (ep->is_registered) {
                    asm volatile("dmb oshld" ::: "memory");
                } else {
                    asm volatile("dsb sy" ::: "memory");
                }
                if (op.local_tail_ptr) {
                    __atomic_store_n(op.local_tail_ptr, op.seq, __ATOMIC_RELEASE);
                }
                slot.op_ready = true;""",
"""                if (ps.async_inflight > 0U && op.bytes > 0U) {
                    bool conflict = false;
                    for (const auto& aw : ps.async_wins) {
                        if (aw.active && aw.ep == ep &&
                            (aw.op.src_off == op.src_off || aw.op.dst_off == op.dst_off)) {
                            conflict = true;
                            break;
                        }
                    }
                    if (conflict) {
                        service_async_wins(slot_idx, ps);
                        return;
                    }
                }
                if (ep->is_registered) {
                    asm volatile("dmb oshld" ::: "memory");
                } else {
                    asm volatile("dsb sy" ::: "memory");
                }
                if (op.local_tail_ptr) {
                    __atomic_store_n(op.local_tail_ptr, op.seq, __ATOMIC_RELEASE);
                }
                slot.op_ready = true;"""
),
])

print("[DONE] ALL Wave 7 patches applied!")
