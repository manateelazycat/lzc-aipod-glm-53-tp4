#!/usr/bin/env python3
"""Patch thor_fabric_tmr_tp4.cpp with instant 3-us FIFO gap-NACK + 4-slot incomplete_wids ring + 180/200 us fast timeout.
Compiles only 1 .cpp file (~15s link, 100% nvcc cache hit!).
"""
from pathlib import Path

p = Path("/home/nvidia/gr8_thor/engine/comms/thor_fabric_tmr_tp4.cpp")
s = p.read_text()

# 1) Fast 180/200 us timeouts (128 KiB window RTT on 25GbE is ~43 us; 4 windows = ~172 us)
s = s.replace(
    "static constexpr auto kAsyncRetransmitTimeout = std::chrono::microseconds(2500);",
    "static constexpr auto kAsyncRetransmitTimeout = std::chrono::microseconds(180);",
)
s = s.replace(
    "static constexpr auto kMultiRetransmitTimeout = std::chrono::microseconds(3000);",
    "static constexpr auto kMultiRetransmitTimeout = std::chrono::microseconds(200);",
)

# 2) Add nacked_mask to RxMsgSlot and 4-slot incomplete_wids ring to PeerWorkerState
old_slot = """    struct RxMsgSlot {
        bool has_msg = false;
        uint32_t msg_id = 0;
        uint64_t done_mask = 0;
        uint64_t full_mask = 0;
    };"""
new_slot = """    struct RxMsgSlot {
        bool has_msg = false;
        uint32_t msg_id = 0;
        uint64_t done_mask = 0;
        uint64_t full_mask = 0;
        uint64_t nacked_mask = 0;
    };"""
if "nacked_mask" not in s:
    assert old_slot in s, "RxMsgSlot not found"
    s = s.replace(old_slot, new_slot, 1)

old_prev = "        uint32_t prev_incomplete_wid = 0;"
new_prev = "        uint32_t incomplete_wids[4] = {0, 0, 0, 0};"
if "incomplete_wids" not in s:
    assert old_prev in s, "prev_incomplete_wid not found"
    s = s.replace(old_prev, new_prev, 1)

# 3) Replace prev_incomplete_wid NACK block with 4-slot FIFO instant NACK (>= 1) + in-window gap-NACK
old_nack_blk = """                        if (h->opcode == TMR_OP_WRITE_DATA || h->opcode == TMR_OP_IMM_DATA) {
                            // If a newer msg_id arrived while an earlier multi-chunk window is still incomplete
                            // (its LAST chunk was dropped), immediately NACK that earlier window!
                            if (ps.prev_incomplete_wid != 0U && ps.prev_incomplete_wid != h->msg_id &&
                                int32_t(h->msg_id - ps.prev_incomplete_wid) >= 2) {
                                RxMsgSlot& pms = ps.msg_slots[ps.prev_incomplete_wid & (MSG_SLOTS - 1U)];
                                if (pms.has_msg && pms.msg_id == ps.prev_incomplete_wid &&
                                    pms.done_mask != pms.full_mask) {
                                    struct tmr_wire_hdr nack{};
                                    nack.opcode = TMR_OP_NACK;
                                    nack.rail_id = uint8_t(ps.port);
                                    nack.msg_id = ps.prev_incomplete_wid;
                                    nack.window_pkts = uint32_t(pms.done_mask & 0xFFFFFFFFULL);
                                    nack.aux = uint32_t(pms.done_mask >> 32);
                                    nack.remote_off = ps.rx_posted_total;
                                    tmr_ctrl_send(pp, &nack);
                                }
                                ps.prev_incomplete_wid = 0U;
                            }

                            const uint32_t chunk_idx = (h->opcode == TMR_OP_IMM_DATA) ? 0U : (h->window_pkts >> 16);
                            const uint32_t win_total = (h->opcode == TMR_OP_IMM_DATA) ? 1U : (h->window_pkts & 0xFFFFU);
                            const uint64_t bit = 1ULL << chunk_idx;
                            const uint64_t full = (win_total >= 64U) ? ~0ULL : ((1ULL << win_total) - 1ULL);
                            RxMsgSlot& ms = ps.msg_slots[h->msg_id & (MSG_SLOTS - 1U)];

                            bool do_copy = false;
                            bool resend_ack = false;
                            if (!ms.has_msg || int32_t(h->msg_id - ms.msg_id) > 0) {
                                ms.has_msg = true;
                                ms.msg_id = h->msg_id;
                                ms.done_mask = 0ULL;
                                ms.full_mask = full;
                                do_copy = true;
                            } else if (ms.msg_id == h->msg_id) {
                                if ((ms.done_mask & bit) == 0ULL) {
                                    do_copy = true;
                                } else if (ms.done_mask == full && (h->flags & TMR_FLAG_LAST)) {
                                    resend_ack = true;
                                }
                            } else if (h->flags & TMR_FLAG_LAST) {
                                resend_ack = true;
                            }

                            if (resend_ack) {
                                ps.rx_dup_ack_cnt.fetch_add(1, std::memory_order_relaxed);
                                struct tmr_wire_hdr ack{};
                                ack.opcode = TMR_OP_WRITE_ACK;
                                ack.rail_id = uint8_t(ps.port);
                                ack.msg_id = h->msg_id;
                                ack.remote_off = ps.rx_posted_total;
                                tmr_ctrl_send(pp, &ack);
                                continue;
                            }
                            if (!do_copy) continue;

                            if (data_len > 0U && !(h->flags & kFabZeroPayload)) {
                                memcpy(base + h->remote_off, payload, data_len);
                            }
                            ms.done_mask |= bit;

                            if (ms.done_mask == full) {
                                if (ps.prev_incomplete_wid == h->msg_id) ps.prev_incomplete_wid = 0U;
                                if (h->flags & kFabHasTail) {
                                    if (is_reg) {
                                        asm volatile("dmb oshst" ::: "memory");
                                    } else {
                                        asm volatile("dsb sy" ::: "memory");
                                    }
                                    const uint64_t seq = (uint64_t(h->aux) << 32) | h->psn;
                                    __atomic_store_n(reinterpret_cast<uint64_t*>(base + h->total_len), seq,
                                                     __ATOMIC_RELEASE);
                                }
                                struct tmr_wire_hdr ack{};
                                ack.opcode = TMR_OP_WRITE_ACK;
                                ack.rail_id = uint8_t(ps.port);
                                ack.msg_id = h->msg_id;
                                ack.remote_off = ps.rx_posted_total;
                                tmr_ctrl_send(pp, &ack);
                            } else if (h->opcode == TMR_OP_WRITE_DATA) {
                                if (h->flags & TMR_FLAG_LAST) {
                                    // Selective-Repeat Fast NACK: immediately request ONLY missing chunk(s) (~15 us recovery!).
                                    struct tmr_wire_hdr nack{};
                                    nack.opcode = TMR_OP_NACK;
                                    nack.rail_id = uint8_t(ps.port);
                                    nack.msg_id = h->msg_id;
                                    nack.window_pkts = uint32_t(ms.done_mask & 0xFFFFFFFFULL);
                                    nack.aux = uint32_t(ms.done_mask >> 32);
                                    nack.remote_off = ps.rx_posted_total;
                                    tmr_ctrl_send(pp, &nack);
                                    ps.prev_incomplete_wid = 0U;
                                } else {
                                    ps.prev_incomplete_wid = h->msg_id;
                                }
                            }
                        }"""

new_nack_blk = """                        if (h->opcode == TMR_OP_WRITE_DATA || h->opcode == TMR_OP_IMM_DATA) {
                            // Dedicated point-to-point FIFO optical link: the instant ANY newer msg_id (>= +1) arrives,
                            // every earlier incomplete multi-chunk window has finished its wire pass -> NACK immediately (~3 us)!
                            for (int iw = 0; iw < 4; ++iw) {
                                const uint32_t pwid = ps.incomplete_wids[iw];
                                if (pwid != 0U && pwid != h->msg_id && int32_t(h->msg_id - pwid) >= 1) {
                                    RxMsgSlot& pms = ps.msg_slots[pwid & (MSG_SLOTS - 1U)];
                                    if (pms.has_msg && pms.msg_id == pwid && pms.done_mask != pms.full_mask) {
                                        struct tmr_wire_hdr nack{};
                                        nack.opcode = TMR_OP_NACK;
                                        nack.rail_id = uint8_t(ps.port);
                                        nack.msg_id = pwid;
                                        nack.window_pkts = uint32_t(pms.done_mask & 0xFFFFFFFFULL);
                                        nack.aux = uint32_t(pms.done_mask >> 32);
                                        nack.remote_off = ps.rx_posted_total;
                                        tmr_ctrl_send(pp, &nack);
                                    }
                                    ps.incomplete_wids[iw] = 0U;
                                }
                            }

                            const uint32_t chunk_idx = (h->opcode == TMR_OP_IMM_DATA) ? 0U : (h->window_pkts >> 16);
                            const uint32_t win_total = (h->opcode == TMR_OP_IMM_DATA) ? 1U : (h->window_pkts & 0xFFFFU);
                            const uint64_t bit = 1ULL << chunk_idx;
                            const uint64_t full = (win_total >= 64U) ? ~0ULL : ((1ULL << win_total) - 1ULL);
                            RxMsgSlot& ms = ps.msg_slots[h->msg_id & (MSG_SLOTS - 1U)];

                            bool do_copy = false;
                            bool resend_ack = false;
                            if (!ms.has_msg || int32_t(h->msg_id - ms.msg_id) > 0) {
                                ms.has_msg = true;
                                ms.msg_id = h->msg_id;
                                ms.done_mask = 0ULL;
                                ms.full_mask = full;
                                ms.nacked_mask = 0ULL;
                                do_copy = true;
                            } else if (ms.msg_id == h->msg_id) {
                                if ((ms.done_mask & bit) == 0ULL) {
                                    do_copy = true;
                                } else if (ms.done_mask == full && (h->flags & TMR_FLAG_LAST)) {
                                    resend_ack = true;
                                }
                            } else if (h->flags & TMR_FLAG_LAST) {
                                resend_ack = true;
                            }

                            if (resend_ack) {
                                ps.rx_dup_ack_cnt.fetch_add(1, std::memory_order_relaxed);
                                struct tmr_wire_hdr ack{};
                                ack.opcode = TMR_OP_WRITE_ACK;
                                ack.rail_id = uint8_t(ps.port);
                                ack.msg_id = h->msg_id;
                                ack.remote_off = ps.rx_posted_total;
                                tmr_ctrl_send(pp, &ack);
                                continue;
                            }
                            if (!do_copy) continue;

                            if (data_len > 0U && !(h->flags & kFabZeroPayload)) {
                                memcpy(base + h->remote_off, payload, data_len);
                            }
                            ms.done_mask |= bit;

                            if (ms.done_mask == full) {
                                for (int iw = 0; iw < 4; ++iw) {
                                    if (ps.incomplete_wids[iw] == h->msg_id) ps.incomplete_wids[iw] = 0U;
                                }
                                if (h->flags & kFabHasTail) {
                                    if (is_reg) {
                                        asm volatile("dmb oshst" ::: "memory");
                                    } else {
                                        asm volatile("dsb sy" ::: "memory");
                                    }
                                    const uint64_t seq = (uint64_t(h->aux) << 32) | h->psn;
                                    __atomic_store_n(reinterpret_cast<uint64_t*>(base + h->total_len), seq,
                                                     __ATOMIC_RELEASE);
                                }
                                struct tmr_wire_hdr ack{};
                                ack.opcode = TMR_OP_WRITE_ACK;
                                ack.rail_id = uint8_t(ps.port);
                                ack.msg_id = h->msg_id;
                                ack.remote_off = ps.rx_posted_total;
                                tmr_ctrl_send(pp, &ack);
                            } else if (h->opcode == TMR_OP_WRITE_DATA) {
                                const uint64_t below_mask = (chunk_idx > 0U) ? ((1ULL << chunk_idx) - 1ULL) : 0ULL;
                                const uint64_t new_gaps = (below_mask & ~ms.done_mask) & ~ms.nacked_mask;
                                if ((h->flags & TMR_FLAG_LAST) || new_gaps != 0ULL) {
                                    // Instant 3-us Selective-Repeat Gap-NACK on any missing chunk OR LAST chunk!
                                    ms.nacked_mask |= (below_mask & ~ms.done_mask);
                                    struct tmr_wire_hdr nack{};
                                    nack.opcode = TMR_OP_NACK;
                                    nack.rail_id = uint8_t(ps.port);
                                    nack.msg_id = h->msg_id;
                                    nack.window_pkts = uint32_t(ms.done_mask & 0xFFFFFFFFULL);
                                    nack.aux = uint32_t(ms.done_mask >> 32);
                                    nack.remote_off = ps.rx_posted_total;
                                    tmr_ctrl_send(pp, &nack);
                                    if (h->flags & TMR_FLAG_LAST) {
                                        for (int iw = 0; iw < 4; ++iw) {
                                            if (ps.incomplete_wids[iw] == h->msg_id) ps.incomplete_wids[iw] = 0U;
                                        }
                                    }
                                }
                                if (!(h->flags & TMR_FLAG_LAST)) {
                                    bool present = false;
                                    int empty = -1;
                                    for (int iw = 0; iw < 4; ++iw) {
                                        if (ps.incomplete_wids[iw] == h->msg_id) { present = true; break; }
                                        if (ps.incomplete_wids[iw] == 0U && empty < 0) empty = iw;
                                    }
                                    if (!present) {
                                        ps.incomplete_wids[empty >= 0 ? empty : (h->msg_id & 3U)] = h->msg_id;
                                    }
                                }
                            }
                        }"""

assert old_nack_blk in s, "old NACK block not found"
s = s.replace(old_nack_blk, new_nack_blk, 1)
p.write_text(s)
print("[ok] thor_fabric_tmr_tp4.cpp instant 3-us gap-NACK + 180/200 us timeout patched")
