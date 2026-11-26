// SPDX-License-Identifier: MIT
// Thor TMR TP4 Fabric: Zero-Proxy, Lock-Free Bijective K_4 Optical Switch RDMA Fabric for gr8 (v1.1.1) on Jetson AGX Thor.
//
// Topology on 4x Jetson AGX Thor (T5000, 4x 25GbE optical breakout ports mgbe0_0..mgbe3_0 on one L2 switch):
//   - On rank r (r in 0..nr-1), hardware port p (p != r) talks EXCLUSIVELY to peer rank p's port r:
//       rank r mgbe{p}_0  <--->  rank p mgbe{r}_0
//   - For TP=4, all 12 directed links in K_4 are bijective with dedicated VDMA2 (ctrl) + VDMA3 (data SPH=1) rings,
//     yielding 75 Gbps TX + 75 Gbps RX simultaneously with ZERO switch output-port incast and ZERO multi-peer contention.
//   - Lock-free thread layout on 14 Neoverse V3AE cores (OS/MGBE IRQs on cores 0..5):
//       * 3 per-peer TX threads pinned to cores 8, 9, 10 (each owns its peer's data_q TX + ctrl_q RX -> 0 locks!)
//       * 3 per-peer RX threads pinned to cores 11, 12, 13 (each owns its peer's data_q RX + ctrl_q TX -> 0 locks!)
//   - GPU-L2 Coherent Registered Memory (posix_memalign + mlock + cudaHostRegisterMapped|Portable) + ARMv9 ISH barriers
//     (dmb ishld / dmb ishst) + 8-byte DMA completion tag eliminating Tegra264 MGBE VDMA Stream-B ordering races.
//   - Full gr8 v1.1.1 Fabric contract: nr=1 (solo) and nr=2..4, uniform/runs/pool/compact, RS/Rs::flat/p2p/skip/order,
//     variable layout (VLayout), and bulk staging (BulkJob).
#include "fabric.h"
#include "fabric_order.h"
#include "bulk_proxy.h"
#include "progress_cpus.h"
#include "tmr.h"

#include <cuda_runtime.h>
#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace g6 {
namespace {

using Clock = std::chrono::steady_clock;

std::atomic<long> g_live_fabrics{0}, g_live_bytes{0};

constexpr int MAX_NR = 4;
constexpr int MAX_PEERS = 3;
constexpr uint64_t kMagic = 0x54484f5246414234ull;  // 'THORFAB4'
constexpr uint64_t kNoTail = ~uint64_t(0);
constexpr uint64_t kDmaTagHi = 0x544D52444D410000ull;  // 'TMRDMA\0\0'
constexpr size_t kSlotStride = 8256U;  // 8192B max payload + 8B DMA tag, 64B aligned (<= MTU 8966)

constexpr uint16_t kFabHasTail = (1U << 2);
constexpr uint16_t kFabZeroPayload = (1U << 3);
constexpr uint16_t kFabPadded = (1U << 4);
constexpr uint32_t kMinWirePayload = 128U;  // >= 192B Ethernet frame avoids Tegra264 MGBE SPH=1 small-frame split quirk

// Fused single-pass memcpy + 32-bit mixed XOR/ADD payload checksum for Tegra264 MGBE Stream-B AXI OOO DMA protection.
// Runs in-register during the mandatory TX/RX copy (zero extra memory pass) and catches any out-of-order 64B AXI burst
// whose trailing DMA completion tag became visible before earlier payload cache lines landed in LPDDR5X.
static inline uint32_t copy_and_cksum32(void* __restrict__ dst, const void* __restrict__ src, uint32_t len) {
    uint64_t h0 = 0x9E3779B97F4A7C15ULL, h1 = 0xBF58476D1CE4E5B9ULL;
    uint64_t h2 = 0x94D049BB133111EBULL, h3 = 0xD6E8FEB86659FD93ULL;
    const uint8_t* s = static_cast<const uint8_t*>(src);
    uint8_t* d = static_cast<uint8_t*>(dst);
    uint32_t i = 0;
    for (; i + 32U <= len; i += 32U) {
        uint64_t w0, w1, w2, w3;
        memcpy(&w0, s + i, 8);
        memcpy(&w1, s + i + 8, 8);
        memcpy(&w2, s + i + 16, 8);
        memcpy(&w3, s + i + 24, 8);
        memcpy(d + i, &w0, 8);
        memcpy(d + i + 8, &w1, 8);
        memcpy(d + i + 16, &w2, 8);
        memcpy(d + i + 24, &w3, 8);
        h0 = (h0 ^ w0) + 0x9E3779B97F4A7C15ULL;
        h1 = (h1 + w1) ^ (w1 >> 17);
        h2 = (h2 ^ w2) + 0xBF58476D1CE4E5B9ULL;
        h3 = (h3 + w3) ^ (w3 >> 23);
    }
    for (; i + 8U <= len; i += 8U) {
        uint64_t w;
        memcpy(&w, s + i, 8);
        memcpy(d + i, &w, 8);
        h0 = (h0 ^ w) + 0x9E3779B97F4A7C15ULL;
    }
    if (i < len) {
        uint64_t tail = 0;
        const uint32_t rem = len - i;
        memcpy(&tail, s + i, rem);
        memcpy(d + i, s + i, rem);
        h1 = (h1 + tail) ^ (tail >> 17);
    }
    uint64_t h = (h0 ^ (h1 * 0x9E3779B97F4A7C15ULL)) + (h2 ^ (h3 * 0xBF58476D1CE4E5B9ULL));
    h ^= h >> 32;
    return uint32_t(h);
}

static inline uint32_t cksum32(const void* src, uint32_t len) {
    uint64_t h0 = 0x9E3779B97F4A7C15ULL, h1 = 0xBF58476D1CE4E5B9ULL;
    uint64_t h2 = 0x94D049BB133111EBULL, h3 = 0xD6E8FEB86659FD93ULL;
    const uint8_t* s = static_cast<const uint8_t*>(src);
    uint32_t i = 0;
    for (; i + 32U <= len; i += 32U) {
        uint64_t w0, w1, w2, w3;
        memcpy(&w0, s + i, 8);
        memcpy(&w1, s + i + 8, 8);
        memcpy(&w2, s + i + 16, 8);
        memcpy(&w3, s + i + 24, 8);
        h0 = (h0 ^ w0) + 0x9E3779B97F4A7C15ULL;
        h1 = (h1 + w1) ^ (w1 >> 17);
        h2 = (h2 ^ w2) + 0xBF58476D1CE4E5B9ULL;
        h3 = (h3 + w3) ^ (w3 >> 23);
    }
    for (; i + 8U <= len; i += 8U) {
        uint64_t w;
        memcpy(&w, s + i, 8);
        h0 = (h0 ^ w) + 0x9E3779B97F4A7C15ULL;
    }
    if (i < len) {
        uint64_t tail = 0;
        memcpy(&tail, s + i, len - i);
        h1 = (h1 + tail) ^ (tail >> 17);
    }
    uint64_t h = (h0 ^ (h1 * 0x9E3779B97F4A7C15ULL)) + (h2 ^ (h3 * 0xBF58476D1CE4E5B9ULL));
    h ^= h >> 32;
    return uint32_t(h);
}



[[noreturn]] void fail_die(const char* what) {
    fprintf(stderr, "Thor TMR TP4 fabric: %s (errno=%d: %s)\n", what, errno, strerror(errno));
    abort();
}

inline void check(bool ok, const char* what) {
    if (!ok) fail_die(what);
}

inline void cu(cudaError_t e) {
    if (e != cudaSuccess) {
        fprintf(stderr, "Thor TMR TP4 fabric: CUDA %s: %s\n", cudaGetErrorName(e), cudaGetErrorString(e));
        abort();
    }
}

bool transfer(int fd, void* buf, size_t n, bool is_send) {
    auto* p = static_cast<char*>(buf);
    while (n > 0) {
        const ssize_t r = is_send ? send(fd, p, n, MSG_NOSIGNAL) : recv(fd, p, n, 0);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        p += r;
        n -= size_t(r);
    }
    return true;
}

// Persistent star TCP control plane: rank 0 holds fds[1..nr-1], rank r>0 holds fds[0] (connection to rank 0).
struct ControlStar {
    int rank = 0;
    int nr = 1;
    std::array<int, MAX_NR> fds{{-1, -1, -1, -1}};

    void connect(const FabricConfig& cfg, int port) {
        rank = cfg.rank;
        nr = int(cfg.ips.size());
        if (nr <= 1) return;

        if (rank == 0) {
            int ls = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
            check(ls >= 0, "tcp socket");
            int one = 1;
            setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
            sockaddr_in a{};
            a.sin_family = AF_INET;
            a.sin_port = htons(uint16_t(port));
            check(inet_pton(AF_INET, cfg.ips[0].c_str(), &a.sin_addr) == 1, "rank0 IP");
            check(bind(ls, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0, "tcp bind");
            check(listen(ls, MAX_NR) == 0, "tcp listen");

            int got = 0;
            const auto deadline = Clock::now() + std::chrono::seconds(600);
            while (got < nr - 1) {
                const auto rem = std::chrono::duration_cast<std::chrono::seconds>(deadline - Clock::now()).count();
                check(rem > 0, "tcp accept timeout");
                fd_set rfds;
                FD_ZERO(&rfds);
                FD_SET(ls, &rfds);
                timeval tv{rem, 0};
                int sr = select(ls + 1, &rfds, nullptr, nullptr, &tv);
                if (sr < 0 && errno == EINTR) continue;
                check(sr == 1, "tcp accept select");
                int fd = accept4(ls, nullptr, nullptr, SOCK_CLOEXEC);
                check(fd >= 0, "tcp accept");
                setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
                timeval timeout{600, 0};
                setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
                setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
                uint32_t peer_rank = 0;
                check(transfer(fd, &peer_rank, sizeof(peer_rank), false), "tcp recv rank");
                check(peer_rank >= 1 && int(peer_rank) < nr && fds[peer_rank] < 0, "tcp bad peer rank");
                fds[peer_rank] = fd;
                got++;
            }
            ::close(ls);
        } else {
            const auto deadline = Clock::now() + std::chrono::seconds(600);
            int fd = -1;
            do {
                fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
                check(fd >= 0, "tcp socket");
                sockaddr_in a{};
                a.sin_family = AF_INET;
                a.sin_port = htons(uint16_t(port));
                check(inet_pton(AF_INET, cfg.ips[0].c_str(), &a.sin_addr) == 1, "rank0 IP");
                if (::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0) break;
                ::close(fd);
                fd = -1;
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            } while (Clock::now() < deadline);
            check(fd >= 0, "tcp connect timeout");
            int one = 1;
            setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
            timeval timeout{600, 0};
            setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
            setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
            uint32_t my_r = uint32_t(rank);
            check(transfer(fd, &my_r, sizeof(my_r), true), "tcp send rank");
            fds[0] = fd;
        }
    }

    // Allgather fixed-size `elem_bytes` from every rank into `out` (size nr * elem_bytes).
    bool allgather(const void* send_buf, void* out_buf, size_t elem_bytes) {
        if (nr <= 1) {
            memcpy(out_buf, send_buf, elem_bytes);
            return true;
        }
        auto* out = static_cast<char*>(out_buf);
        if (rank == 0) {
            memcpy(out, send_buf, elem_bytes);
            for (int p = 1; p < nr; ++p) {
                if (!transfer(fds[p], out + size_t(p) * elem_bytes, elem_bytes, false)) return false;
            }
            for (int p = 1; p < nr; ++p) {
                if (!transfer(fds[p], out, size_t(nr) * elem_bytes, true)) return false;
            }
        } else {
            if (!transfer(fds[0], const_cast<void*>(send_buf), elem_bytes, true)) return false;
            if (!transfer(fds[0], out, size_t(nr) * elem_bytes, false)) return false;
        }
        return true;
    }

    bool barrier() {
        if (nr <= 1) return true;
        uint64_t mine = kMagic;
        uint64_t all[MAX_NR]{};
        if (!allgather(&mine, all, sizeof(mine))) return false;
        for (int p = 0; p < nr; ++p) {
            if (all[p] != kMagic) return false;
        }
        return true;
    }

    void close() {
        for (int& fd : fds) {
            if (fd >= 0) {
                ::close(fd);
                fd = -1;
            }
        }
    }
};

struct FlatOp {
    const unsigned long long* db_ptr = nullptr;
    uint64_t db_val = 0;
    bool db_exact = false;

    uint8_t n_waits = 0;
    const unsigned long long* wait_ptrs[MAX_PEERS]{};
    uint64_t wait_val = 0;
    bool wait_exact = false;

    // Optional local tail writeback in sender's send slot (for Rs::flat contract).
    unsigned long long* local_tail_ptr = nullptr;

    size_t src_off = 0;
    size_t dst_off = 0;
    size_t bytes = 0;
    uint64_t tail_off = kNoTail;
    uint64_t seq = 0;
    bool sync_ack = false;
    bool noop = false;
};

struct WinState {
    uint32_t wid = 0;
    uint32_t win_start = 0;
    uint32_t win_cnt = 0;
    bool inline_tail = false;
    bool acked = false;
    Clock::time_point sent_at{};
};

struct StepSlot {
    std::vector<FlatOp> ops;
    uint32_t num_ops = 0;
    uint32_t cur_op = 0;
    bool op_ready = false;
    Clock::time_point wait_started{};
    bool wait_timer_set = false;

    bool xfer_active = false;
    uint32_t small_wid = 0;
    Clock::time_point small_sent_at{};

    // Per-peer 25GbE rail window parameters:
    // - Multi-window prefill/bulk: 16 chunks = 128 KiB x 4 windows = 512 KiB in-flight/peer (zero switch RX FIFO drops!).
    // - Single-window decode AsyncWin: up to 48 chunks = 384 KiB (covers 100% of decode M=1..32 with 0.5-RTT!).
    static constexpr uint32_t WIN_CHUNKS = 16U;
    static constexpr uint32_t ASYNC_SINGLE_WIN_CHUNKS = 48U;
    static constexpr uint32_t MAX_PIPE = 4U;
    uint32_t total_chunks = 0;
    uint32_t total_wins = 0;
    uint32_t next_win_idx = 0;
    uint32_t acked_wins = 0;
    std::array<WinState, MAX_PIPE> pipe{};
};

struct PeerQueue {
    static constexpr uint32_t RING_CAP = 4096U;
    alignas(64) std::atomic<uint64_t> ring_prod{0};
    alignas(64) std::atomic<uint64_t> ring_cons{0};
    std::vector<StepSlot> ring;

    void init_ring(size_t initial_ops_hint) {
        ring.resize(RING_CAP);
        for (uint32_t idx = 0; idx < std::min<uint32_t>(RING_CAP, 16U); ++idx) {
            ring[idx].ops.resize(initial_ops_hint);
        }
    }
};

struct FabricEndpoint {
    char* region = nullptr;
    size_t region_bytes = 0;
    unsigned* error_ptr = nullptr;
    uint32_t fabric_id = 0;
    bool is_registered = true;
    bool is_bulk = false;
    int nr = 1;
    std::atomic<bool> active{false};
    std::atomic<long> pending{0};
    std::array<PeerQueue, MAX_PEERS> pq;  // indexed by peer slot 0..(nr-2)
};

// Process-wide singleton managing the 3 bijective K_4 optical ports on /dev/mgbe_zc.
struct TmrTp4Engine {
    static constexpr uint32_t MAX_FABRICS = 32U;
    static constexpr uint32_t RX_SLOTS = 2048U;       // Divides TMR_RING_SZ (4096)
    static constexpr uint32_t RX_REFILL_BATCH = 32U;  // Divides RX_SLOTS
    static constexpr uint32_t TX_SCRATCH_SLOTS = 512U;
    static constexpr uint32_t MSG_SLOTS = 4096U;
    static constexpr uint32_t ASYNC_ACK_CAP = 64U;
    static constexpr uint32_t MAX_PEER_MULTI_PIPE = 4U;  // Total in-flight 128 KiB windows across ALL fabrics per peer
    static inline std::chrono::microseconds async_rtx_timeout() {
        static int us = -1;
        if (us < 0) { const char* e = std::getenv("THOR_TMR_RTX_US"); us = (e && e[0]) ? std::atoi(e) : 250; if (us < 80) us = 80; }
        return std::chrono::microseconds(us);
    }
    static inline std::chrono::microseconds multi_rtx_timeout() {
        static int us = -1;
        if (us < 0) { const char* e = std::getenv("THOR_TMR_RTX_MULTI_US"); us = (e && e[0]) ? std::atoi(e) : (int(async_rtx_timeout().count()) + 100); if (us < 100) us = 100; }
        return std::chrono::microseconds(us);
    }
    static inline uint32_t tx_mtu() {
        static uint32_t v = 0U;
        if (v == 0U) {
            const char* e = std::getenv("THOR_TMR_MTU");
            uint32_t req = (e && e[0]) ? uint32_t(std::atoi(e)) : TMR_MAX_PAYLOAD;
            if (req < 1024U) req = 1024U;
            if (req > TMR_MAX_PAYLOAD) req = TMR_MAX_PAYLOAD;
            req &= ~63U;
            v = req ? req : TMR_MAX_PAYLOAD;
        }
        return v;
    }

    // Single-threaded per peer RX thread -> zero locks!
    struct RxMsgSlot {
        bool has_msg = false;
        uint32_t msg_id = 0;
        uint64_t done_mask = 0;
        uint64_t full_mask = 0;
        uint64_t nacked_mask = 0;
    };

    struct AsyncWin {
        FabricEndpoint* ep = nullptr;
        FlatOp op{};
        WinState w{};
        bool is_imm = false;
        bool force_zero_payload = false;
        bool active = false;
    };

    struct alignas(64) PeerWorkerState {
        int peer_rank = -1;
        uint32_t port = 0;
        int tx_cpu = -1;
        int rx_cpu = -1;

        // TX-thread private state (0 locks, 0 cross-thread atomics)
        uint64_t tx_sent_total = 0;
        uint64_t tx_credit_limit = RX_SLOTS;
        uint32_t tx_scratch_idx = 0;
        uint16_t tx_gen = 0;
        uint32_t next_msg_id = 1;
        uint32_t async_inflight = 0;
        uint32_t multi_inflight = 0;
        Clock::time_point tx_pace_next{};
        std::array<AsyncWin, ASYNC_ACK_CAP> async_wins{};
        std::array<uint32_t, MSG_SLOTS> ack_slots{};
        std::array<uint32_t, MSG_SLOTS> nack_wid{};
        std::array<uint64_t, MSG_SLOTS> nack_mask{};

        // RX-thread private state (0 locks!)
        uint64_t rx_posted_total = RX_SLOTS;
        uint32_t incomplete_wids[4] = {0, 0, 0, 0};
        uint16_t last_rx_gen = 0;
        bool has_rx_gen = false;
        std::array<RxMsgSlot, MSG_SLOTS> msg_slots{};

        // Lifecycle / quiesce / diagnostic counters
        std::atomic<FabricEndpoint*> tx_current_ep{nullptr};
        std::atomic<bool> rx_busy{false};
        std::atomic<uint64_t> rtx_async_cnt{0};
        std::atomic<uint64_t> rtx_small_cnt{0};
        std::atomic<uint64_t> rtx_multi_cnt{0};
        std::atomic<uint64_t> rtx_nack_cnt{0};
        std::atomic<uint64_t> rx_err_cnt{0};
        std::atomic<uint64_t> rx_tag_tmo_cnt{0};
        std::atomic<uint64_t> rx_axi_ooo_cnt{0};
        std::atomic<uint64_t> rx_dup_ack_cnt{0};
        std::atomic<uint64_t> ctrl_bad_cnt{0};
        std::atomic<uint64_t> credit_stall_cnt{0};
        std::atomic<uint64_t> credit_resync_cnt{0};

        std::thread tx_thread;
        std::thread rx_thread;
    };

    std::mutex init_mu;
    bool initialized = false;
    int my_rank = -1;
    int world_nr = 0;
    int n_peers = 0;
    std::array<int, MAX_NR> peer_to_slot{{-1, -1, -1, -1}};
    std::array<int, MAX_PEERS> slot_to_peer{{-1, -1, -1}};

    struct tmr_ctx* ctx = nullptr;
    struct tmr_mr* mr = nullptr;
    uint8_t* rx_bounce = nullptr;
    uint8_t* tx_scratch = nullptr;
    uint64_t tx_scratch_off = 0;

    std::array<PeerWorkerState, MAX_PEERS> peers{};

    std::atomic<uint32_t> max_fid_bound{0};
    std::array<std::atomic<char*>, MAX_FABRICS> regions{};
    std::array<std::atomic<bool>, MAX_FABRICS> region_registered{};
    std::array<std::atomic<bool>, MAX_FABRICS> region_is_bulk{};
    std::array<std::atomic<FabricEndpoint*>, MAX_FABRICS> endpoints{};
    std::atomic<bool> stop_flag{false};

    static TmrTp4Engine& instance() {
        static TmrTp4Engine eng;
        return eng;
    }

    ~TmrTp4Engine() {
        if (initialized) {
            stop_flag.store(true, std::memory_order_release);
            for (int k = 0; k < n_peers; ++k) {
                if (peers[k].tx_thread.joinable()) peers[k].tx_thread.join();
                if (peers[k].rx_thread.joinable()) peers[k].rx_thread.join();
            }
            uint64_t tot_async = 0, tot_small = 0, tot_multi = 0, tot_nack = 0;
            uint64_t tot_rxerr = 0, tot_tag = 0, tot_ooo = 0, tot_dup = 0, tot_cbad = 0, tot_cstall = 0, tot_csync = 0;
            for (int k = 0; k < n_peers; ++k) {
                tot_async += peers[k].rtx_async_cnt.load(std::memory_order_relaxed);
                tot_small += peers[k].rtx_small_cnt.load(std::memory_order_relaxed);
                tot_multi += peers[k].rtx_multi_cnt.load(std::memory_order_relaxed);
                tot_nack += peers[k].rtx_nack_cnt.load(std::memory_order_relaxed);
                tot_rxerr += peers[k].rx_err_cnt.load(std::memory_order_relaxed);
                tot_tag += peers[k].rx_tag_tmo_cnt.load(std::memory_order_relaxed);
                tot_ooo += peers[k].rx_axi_ooo_cnt.load(std::memory_order_relaxed);
                tot_dup += peers[k].rx_dup_ack_cnt.load(std::memory_order_relaxed);
                tot_cbad += peers[k].ctrl_bad_cnt.load(std::memory_order_relaxed);
                tot_cstall += peers[k].credit_stall_cnt.load(std::memory_order_relaxed);
                tot_csync += peers[k].credit_resync_cnt.load(std::memory_order_relaxed);
            }
            fprintf(stderr,
                    "[Thor TMR TP4 r%d] Shutdown stats: rtx(async=%llu small=%llu multi=%llu nack=%llu) "
                    "rx(err=%llu tag_tmo=%llu axi_ooo=%llu dup_ack=%llu) ctrl_bad=%llu credit(stall=%llu resync=%llu)\n",
                    my_rank,
                    static_cast<unsigned long long>(tot_async),
                    static_cast<unsigned long long>(tot_small),
                    static_cast<unsigned long long>(tot_multi),
                    static_cast<unsigned long long>(tot_nack),
                    static_cast<unsigned long long>(tot_rxerr),
                    static_cast<unsigned long long>(tot_tag),
                    static_cast<unsigned long long>(tot_ooo),
                    static_cast<unsigned long long>(tot_dup),
                    static_cast<unsigned long long>(tot_cbad),
                    static_cast<unsigned long long>(tot_cstall),
                    static_cast<unsigned long long>(tot_csync));
            if (mr) tmr_mr_dereg(ctx, mr);
            if (ctx) tmr_ctx_close(ctx);
        }
    }

    static inline uint32_t alloc_msg_id(PeerWorkerState& ps) {
        uint32_t id = ps.next_msg_id++;
        if (id == 0U) id = ps.next_msg_id++;
        return id;
    }

    static inline uint16_t next_gen(PeerWorkerState& ps) {
        return ++ps.tx_gen;  // Monotonic mod-65536 (kDmaTagHi | 0 != 0ULL, so 0 is a valid distinct tag!)
    }

    inline void poll_ctrl_queue(PeerWorkerState& ps) {
        struct tmr_pmd_port* pp = &ctx->ports[ps.port];
        struct tmr_pmd_queue* cq = &pp->ctrl_q;
        struct tmr_wire_hdr chdr{};
        for (;;) {
            const uint32_t before = cq->rx_cons;
            const int ok = tmr_ctrl_poll(pp, &chdr);
            if (cq->rx_cons == before) break;  // Ring empty (OWN=1)
            if (ok <= 0) {
                ps.ctrl_bad_cnt.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            if (chdr.opcode == TMR_OP_CREDIT) {
                if (chdr.remote_off > ps.tx_credit_limit) {
                    ps.tx_credit_limit = chdr.remote_off;
                }
            } else if (chdr.opcode == TMR_OP_WRITE_ACK) {
                if (chdr.remote_off > ps.tx_credit_limit) {
                    ps.tx_credit_limit = chdr.remote_off;
                }
                ps.ack_slots[chdr.msg_id & (MSG_SLOTS - 1U)] = chdr.msg_id;
            } else if (chdr.opcode == TMR_OP_NACK) {
                if (chdr.remote_off > ps.tx_credit_limit) {
                    ps.tx_credit_limit = chdr.remote_off;
                }
                const uint32_t nidx = chdr.msg_id & (MSG_SLOTS - 1U);
                ps.nack_wid[nidx] = chdr.msg_id;
                ps.nack_mask[nidx] = uint64_t(chdr.window_pkts) | (uint64_t(chdr.aux) << 32);
            }
        }
    }

    inline void send_credit_probe(int slot_idx, PeerWorkerState& ps) {
        uint16_t gen = 0;
        uint32_t wire_len = 0;
        bool padded = false;
        const uint64_t src_iova = stage_tx_with_tag(slot_idx, ps, nullptr, 0U, &gen, &wire_len, &padded);
        struct tmr_wire_hdr hdr{};
        hdr.opcode = TMR_OP_CREDIT;
        hdr.rail_id = uint8_t(ps.port);
        hdr.flags = kFabZeroPayload | (padded ? kFabPadded : 0U);
        hdr.remote_off = ps.tx_sent_total;
        hdr.pad = gen;
        tmr_data_tx_gather(&ctx->ports[ps.port], &hdr, src_iova, wire_len, 1);
    }

    inline void take_credit(int slot_idx, PeerWorkerState& ps) {
        if (ps.tx_credit_limit <= ps.tx_sent_total + 512U) poll_ctrl_queue(ps);
        if (ps.tx_sent_total >= ps.tx_credit_limit) {
            ps.credit_stall_cnt.fetch_add(1, std::memory_order_relaxed);
            struct tmr_pmd_queue* dq = &ctx->ports[ps.port].data_q;
            // CRITICAL: flush any batched un-rung TX descriptors before waiting for TX drain!
            tmr_data_ring_tx_doorbell(dq);
            auto stall_t0 = Clock::now();
            bool tx_drained = false;
            while (ps.tx_sent_total >= ps.tx_credit_limit && !stop_flag.load(std::memory_order_relaxed)) {
                poll_ctrl_queue(ps);
                tmr_data_reclaim_tx(dq);
                if (ps.tx_sent_total >= ps.tx_credit_limit) {
                    if (!tx_drained) {
                        if (dq->tx_prod == dq->tx_cons) {
                            tx_drained = true;
                            stall_t0 = Clock::now();
                        }
                    } else {
                        const auto now = Clock::now();
                        // Wait 2000 us after local TX ring is 100% empty so all wire-in-flight frames
                        // are drained by peer RX before resyncing credits (guarantees ZERO rx_bounce wrap!).
                        if (now - stall_t0 > std::chrono::microseconds(5000)) {
                            ps.credit_resync_cnt.fetch_add(1, std::memory_order_relaxed);
                            send_credit_probe(slot_idx, ps);
                            tx_drained = false;
                            stall_t0 = now;
                        }
                    }
                    asm volatile("yield" ::: "memory");
                }
            }
        }
        ps.tx_sent_total++;
    }

    inline uint64_t stage_tx_with_tag(int slot_idx, PeerWorkerState& ps, const void* src,
                                      uint32_t data_len, uint16_t* out_gen,
                                      uint32_t* out_wire_len, bool* out_padded,
                                      uint32_t* out_ck32 = nullptr) {
        struct tmr_pmd_queue* dq = &ctx->ports[ps.port].data_q;
        // Guarantee the scratch slot being reused is no longer in-flight in the MGBE TX ring.
        if ((dq->tx_prod - dq->tx_cons) >= (TX_SCRATCH_SLOTS - 4U) * 2U) {
            tmr_data_ring_tx_doorbell(dq);
        }
        while ((dq->tx_prod - dq->tx_cons) >= (TX_SCRATCH_SLOTS - 4U) * 2U) {
            if (tmr_data_reclaim_tx(dq) == 0U) {
                poll_ctrl_queue(ps);
                asm volatile("yield" ::: "memory");
            }
        }
        const uint16_t gen = next_gen(ps);
        *out_gen = gen;
        const uint32_t sidx = (ps.tx_scratch_idx++) & (TX_SCRATCH_SLOTS - 1U);
        const size_t soff = (size_t(slot_idx) * TX_SCRATCH_SLOTS + sidx) * kSlotStride;
        uint8_t* dst = tx_scratch + soff;
        uint32_t ck32 = 0U;
        if (data_len > 0U) {
            ck32 = copy_and_cksum32(dst, src, data_len);
        }
        if (out_ck32) *out_ck32 = ck32;
        uint32_t wire_len = data_len + 8U;
        bool padded = false;
        if (wire_len < kMinWirePayload) {
            // Pad small payloads to 128B (192B Ethernet frame) so MGBE SPH=1 always splits cleanly to Stream-B.
            // Store true data_len at [wire_len - 12] and DMA completion tag at [wire_len - 8].
            wire_len = kMinWirePayload;
            padded = true;
            *reinterpret_cast<uint32_t*>(dst + wire_len - 12U) = data_len;
        }
        *reinterpret_cast<uint64_t*>(dst + wire_len - 8U) = kDmaTagHi | uint64_t(gen);
        *out_wire_len = wire_len;
        *out_padded = padded;
        return mr->iova[ps.port] + tx_scratch_off + soff;
    }

    static inline uint32_t tx_pace_ns_per_8k() {
        static int ns = -1;
        if (ns < 0) {
            const char* e = std::getenv("THOR_TMR_PACE_NS");
            ns = (e && e[0]) ? std::atoi(e) : 2600;  // 2.60 us / 8 KiB ~= 25.2 Gbps exact wire rate
            if (ns < 0) ns = 0;
        }
        return uint32_t(ns);
    }

    inline void pace_tx_wire(PeerWorkerState& ps, uint32_t wire_len) {
        const uint32_t ns8k = tx_pace_ns_per_8k();
        if (ns8k == 0U || wire_len < 1024U) return;
        const auto now = Clock::now();
        if (ps.tx_pace_next > now) {
            while (Clock::now() < ps.tx_pace_next) {
                asm volatile("yield" ::: "memory");
            }
        }
        const auto cur = (ps.tx_pace_next > now) ? ps.tx_pace_next : now;
        const uint64_t dur_ns = (uint64_t(wire_len) * ns8k) >> 13;
        ps.tx_pace_next = cur + std::chrono::nanoseconds(dur_ns);
    }

    void send_window_chunks(int slot_idx, PeerWorkerState& ps, FabricEndpoint* ep,
                            const FlatOp& op, const WinState& w, uint64_t skip_mask = 0ULL) {
        const uint16_t win_tail_flag = w.inline_tail ? kFabHasTail : 0U;
        struct tmr_pmd_port* pp = &ctx->ports[ps.port];

        uint32_t last_c = w.win_cnt;
        uint32_t to_send = 0U;
        for (uint32_t c = 0; c < w.win_cnt; ++c) {
            if ((skip_mask & (1ULL << c)) == 0ULL) {
                last_c = c;
                to_send++;
            }
        }
        if (to_send == 0U) {
            // All chunks already received on peer (ACK was lost): resend last chunk to trigger immediate dup-ACK.
            last_c = w.win_cnt - 1U;
            skip_mask &= ~(1ULL << last_c);
            to_send = 1U;
        }
        const bool ring_each = (to_send <= 16U);
        uint32_t sent = 0U;

        for (uint32_t c = 0; c < w.win_cnt; ++c) {
            if ((skip_mask & (1ULL << c)) != 0ULL) continue;
            const uint32_t p = w.win_start + c;
            const uint32_t mtu = tx_mtu();
            const size_t off = size_t(p) * mtu;
            const uint32_t clen = uint32_t(std::min<size_t>(mtu, op.bytes - off));
            const bool is_last = (c == last_c);
            const int ring = (ring_each || is_last || ((sent & 3U) == 3U)) ? 1 : 0;
            sent++;

            uint16_t gen = 0;
            uint32_t wire_len = 0;
            bool padded = false;
            uint32_t ck32 = 0;
            const uint64_t chunk_iova =
                stage_tx_with_tag(slot_idx, ps, ep->region + op.src_off + off, clen, &gen, &wire_len, &padded, &ck32);

            struct tmr_wire_hdr hdr{};
            hdr.opcode = TMR_OP_WRITE_DATA;
            hdr.rail_id = uint8_t(ps.port);
            hdr.flags = win_tail_flag | (is_last ? TMR_FLAG_LAST : 0U) | (padded ? kFabPadded : 0U);
            hdr.msg_id = w.wid;
            hdr.rkey = (ck32 << 16) | (ep->fabric_id & 0xFFFFU);
            hdr.remote_off = (uint64_t(ck32 >> 16) << 48) | ((op.dst_off + off) & 0x0000FFFFFFFFFFFFULL);
            hdr.total_len = w.inline_tail ? op.tail_off : 0ULL;
            hdr.window_pkts = (c << 16) | w.win_cnt;
            hdr.psn = uint32_t(op.seq & 0xFFFFFFFFULL);
            hdr.aux = uint32_t(op.seq >> 32);
            hdr.pad = gen;

            take_credit(slot_idx, ps);
            if (w.win_cnt > 1U || op.sync_ack) pace_tx_wire(ps, wire_len);
            tmr_data_tx_gather(pp, &hdr, chunk_iova, wire_len, ring);
        }
    }

    void send_small_imm(int slot_idx, PeerWorkerState& ps, FabricEndpoint* ep,
                        const FlatOp& op, uint32_t wid, bool force_zero_payload = false) {
        const bool has_tail = (op.tail_off != kNoTail);
        uint16_t flags = TMR_FLAG_LAST | (has_tail ? kFabHasTail : 0U);
        const uint32_t data_len = (force_zero_payload || op.bytes == 0U) ? 0U : uint32_t(op.bytes);
        if (data_len == 0U) flags |= kFabZeroPayload;

        uint16_t gen = 0;
        uint32_t wire_len = 0;
        bool padded = false;
        uint32_t ck32 = 0;
        const uint64_t src_iova =
            stage_tx_with_tag(slot_idx, ps, ep->region + op.src_off, data_len, &gen, &wire_len, &padded, &ck32);
        if (padded) flags |= kFabPadded;

        struct tmr_wire_hdr hdr{};
        hdr.opcode = TMR_OP_IMM_DATA;
        hdr.rail_id = uint8_t(ps.port);
        hdr.flags = flags;
        hdr.msg_id = wid;
        hdr.rkey = (ck32 << 16) | (ep->fabric_id & 0xFFFFU);
        hdr.remote_off = (uint64_t(ck32 >> 16) << 48) | (op.dst_off & 0x0000FFFFFFFFFFFFULL);
        hdr.total_len = has_tail ? op.tail_off : 0ULL;
        hdr.psn = uint32_t(op.seq & 0xFFFFFFFFULL);
        hdr.aux = uint32_t(op.seq >> 32);
        hdr.pad = gen;

        take_credit(slot_idx, ps);
        if (op.sync_ack && wire_len >= 1024U) pace_tx_wire(ps, wire_len);
        tmr_data_tx_gather(&ctx->ports[ps.port], &hdr, src_iova, wire_len, 1);
    }

    void service_async_wins(int slot_idx, PeerWorkerState& ps) {
        if (ps.async_inflight == 0U) return;
        poll_ctrl_queue(ps);
        Clock::time_point now{};
        bool have_now = false;
        for (auto& aw : ps.async_wins) {
            if (!aw.active) continue;
            if (!aw.ep->active.load(std::memory_order_relaxed)) {
                aw.ep->pending.fetch_sub(1, std::memory_order_release);
                aw.ep = nullptr;
                aw.active = false;
                ps.async_inflight--;
                continue;
            }
            const uint32_t mslot = aw.w.wid & (MSG_SLOTS - 1U);
            if (ps.ack_slots[mslot] == aw.w.wid) {
                aw.ep->pending.fetch_sub(1, std::memory_order_release);
                aw.ep = nullptr;
                aw.active = false;
                ps.async_inflight--;
                continue;
            }
            if (!aw.is_imm && ps.nack_wid[mslot] == aw.w.wid) {
                const uint64_t done_mask = ps.nack_mask[mslot];
                ps.nack_wid[mslot] = 0U;
                ps.rtx_nack_cnt.fetch_add(1, std::memory_order_relaxed);
                send_window_chunks(slot_idx, ps, aw.ep, aw.op, aw.w, done_mask);
                aw.w.sent_at = Clock::now();
                continue;
            }
            if (!have_now) {
                now = Clock::now();
                have_now = true;
            }
            if (now - aw.w.sent_at > async_rtx_timeout()) {
                ps.rtx_async_cnt.fetch_add(1, std::memory_order_relaxed);
                if (aw.is_imm) {
                    send_small_imm(slot_idx, ps, aw.ep, aw.op, aw.w.wid, aw.force_zero_payload);
                } else {
                    send_window_chunks(slot_idx, ps, aw.ep, aw.op, aw.w);
                }
                aw.w.sent_at = Clock::now();
            }
        }
    }

    bool enqueue_async_imm(int slot_idx, PeerWorkerState& ps, FabricEndpoint* ep,
                           const FlatOp& op, bool force_zero_payload) {
        if (ps.async_inflight >= ASYNC_ACK_CAP) {
            service_async_wins(slot_idx, ps);
            if (ps.async_inflight >= ASYNC_ACK_CAP) return false;
        }
        for (auto& aw : ps.async_wins) {
            if (!aw.active) {
                aw.ep = ep;
                aw.op = op;
                aw.w.wid = alloc_msg_id(ps);
                aw.w.win_start = 0U;
                aw.w.win_cnt = 1U;
                aw.w.inline_tail = (op.tail_off != kNoTail);
                aw.w.acked = false;
                aw.is_imm = true;
                aw.force_zero_payload = force_zero_payload;
                ep->pending.fetch_add(1, std::memory_order_relaxed);
                send_small_imm(slot_idx, ps, ep, op, aw.w.wid, force_zero_payload);
                aw.w.sent_at = Clock::now();
                aw.active = true;
                ps.async_inflight++;
                return true;
            }
        }
        return false;
    }

    static inline bool word_ready(const unsigned long long* p, uint64_t val, bool exact, unsigned* err_ptr) {
        if (!p) return true;
        const uint64_t obs = __atomic_load_n(p, __ATOMIC_ACQUIRE);
        if (obs == val || (!exact && obs >= val)) return true;
        if (exact && obs > val) {
            __atomic_store_n(err_ptr, 0x7a000006u, __ATOMIC_RELEASE);
        }
        return false;
    }

    static inline bool op_waits_ready(const FlatOp& op, unsigned* err_ptr) {
        if (!word_ready(op.db_ptr, op.db_val, op.db_exact, err_ptr)) return false;
        for (uint8_t w = 0; w < op.n_waits; ++w) {
            if (!word_ready(op.wait_ptrs[w], op.wait_val, op.wait_exact, err_ptr)) return false;
        }
        return true;
    }

    void drive_endpoint_peer(int slot_idx, PeerWorkerState& ps, FabricEndpoint* ep) {
        PeerQueue& pq = ep->pq[slot_idx];
        while (ep->active.load(std::memory_order_relaxed)) {
            if (ps.async_inflight > 0U) service_async_wins(slot_idx, ps);

            const uint64_t cons = pq.ring_cons.load(std::memory_order_relaxed);
            const uint64_t prod = pq.ring_prod.load(std::memory_order_acquire);
            if (cons == prod) return;

            StepSlot& slot = pq.ring[cons & (PeerQueue::RING_CAP - 1U)];
            if (slot.cur_op >= slot.num_ops) {
                pq.ring_cons.store(cons + 1U, std::memory_order_release);
                ep->pending.fetch_sub(1, std::memory_order_release);
                continue;
            }

            if (__atomic_load_n(ep->error_ptr, __ATOMIC_ACQUIRE) != 0U) return;

            const FlatOp& op = slot.ops[slot.cur_op];

            if (!slot.op_ready) {
                bool ready = false;
                for (unsigned spin = 0; spin < 32U; ++spin) {
                    if (op_waits_ready(op, ep->error_ptr)) {
                        ready = true;
                        break;
                    }
                    if (ps.async_inflight > 0U && (spin & 7U) == 7U) service_async_wins(slot_idx, ps);
                }
                if (!ready) {
                    if (!slot.wait_timer_set) {
                        slot.wait_started = Clock::now();
                        slot.wait_timer_set = true;
                    } else if (Clock::now() - slot.wait_started > std::chrono::seconds(30)) {
                        fprintf(stderr, "[Thor TMR TP4 r%d->p%d] proxy TIMEOUT waiting doorbell/credit\n",
                                my_rank, ps.peer_rank);
                        __atomic_store_n(ep->error_ptr, 0x70000000u, __ATOMIC_RELEASE);
                    }
                    return;
                }
                if (ps.async_inflight > 0U && op.bytes > 0U) {
                    bool conflict = false;
                    for (const auto& aw : ps.async_wins) {
                        if (aw.active && aw.ep == ep &&
                            ((aw.op.src_off < op.src_off + op.bytes && op.src_off < aw.op.src_off + aw.op.bytes) ||
                             (aw.op.dst_off < op.dst_off + op.bytes && op.dst_off < aw.op.dst_off + aw.op.bytes))) {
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

                slot.op_ready = true;
                slot.wait_timer_set = false;
                slot.xfer_active = false;
            }

            if (op.noop) {
                slot.cur_op++;
                slot.op_ready = false;
                continue;
            }

            // Lossless 0.5-RTT AsyncWin path for decode collectives (<= 8 KiB) without sync_ack.
            // Never uses wid=0: guaranteed ACK + retransmit on rare optical CRC errors, zero decode latency penalty.
            const uint32_t mtu = tx_mtu();
            if (op.bytes <= mtu && !op.sync_ack && !slot.xfer_active) {
                if (enqueue_async_imm(slot_idx, ps, ep, op, /*force_zero_payload=*/false)) {
                    slot.cur_op++;
                    slot.op_ready = false;
                    continue;
                }
                // Fall through to sync_ack if ASYNC_ACK_CAP (64) is saturated.
            }

            // Small message requiring synchronous ACK (bulk range <= 8 KiB, post_flag, or AsyncWin fallback).
            if (op.bytes <= mtu) {
                if (!slot.xfer_active) {
                    slot.small_wid = alloc_msg_id(ps);
                    send_small_imm(slot_idx, ps, ep, op, slot.small_wid);
                    slot.small_sent_at = Clock::now();
                    slot.xfer_active = true;
                }
                poll_ctrl_queue(ps);
                if (ps.ack_slots[slot.small_wid & (MSG_SLOTS - 1U)] == slot.small_wid) {
                    slot.cur_op++;
                    slot.op_ready = false;
                    slot.xfer_active = false;
                    continue;
                }
                if (Clock::now() - slot.small_sent_at > async_rtx_timeout()) {
                    ps.rtx_small_cnt.fetch_add(1, std::memory_order_relaxed);
                    send_small_imm(slot_idx, ps, ep, op, slot.small_wid);
                    slot.small_sent_at = Clock::now();
                }
                return;
            }

            const uint32_t tot_chunks = uint32_t((op.bytes + mtu - 1U) / mtu);

            // Non-blocking AsyncWin lossless path for single-window (<= 384 KiB) collectives (100% of decode M=1..32!).
            if (tot_chunks <= StepSlot::ASYNC_SINGLE_WIN_CHUNKS && !op.sync_ack && !slot.xfer_active &&
                ps.async_inflight < ASYNC_ACK_CAP) {
                for (auto& aw : ps.async_wins) {
                    if (!aw.active) {
                        aw.ep = ep;
                        aw.op = op;
                        aw.w.wid = alloc_msg_id(ps);
                        aw.w.win_start = 0U;
                        aw.w.win_cnt = tot_chunks;
                        aw.w.inline_tail = (op.tail_off != kNoTail);
                        aw.w.acked = false;
                        aw.is_imm = false;
                        aw.force_zero_payload = false;
                        ep->pending.fetch_add(1, std::memory_order_relaxed);
                        send_window_chunks(slot_idx, ps, ep, op, aw.w);
                        aw.w.sent_at = Clock::now();
                        aw.active = true;
                        ps.async_inflight++;
                        break;
                    }
                }
                slot.cur_op++;
                slot.op_ready = false;
                continue;
            }

            const uint32_t tot_wins = uint32_t((tot_chunks + StepSlot::WIN_CHUNKS - 1U) / StepSlot::WIN_CHUNKS);

            // Pipelined multi-window path for large prefill / bulk bursts (4 windows x 128 KiB = 512 KiB in flight/peer).
            if (!slot.xfer_active) {
                slot.total_chunks = tot_chunks;
                slot.total_wins = tot_wins;
                slot.next_win_idx = 0;
                slot.acked_wins = 0;
                slot.small_wid = 0U;
                for (auto& w : slot.pipe) w = WinState{};
                slot.xfer_active = true;
            }

            poll_ctrl_queue(ps);
            const auto now = Clock::now();

            for (auto& w : slot.pipe) {
                if (w.wid == 0U || w.acked) continue;
                const uint32_t mslot = w.wid & (MSG_SLOTS - 1U);
                if (ps.ack_slots[mslot] == w.wid) {
                    w.acked = true;
                    slot.acked_wins++;
                    if (ps.multi_inflight > 0U) ps.multi_inflight--;
                } else if (ps.nack_wid[mslot] == w.wid) {
                    const uint64_t done_mask = ps.nack_mask[mslot];
                    ps.nack_wid[mslot] = 0U;
                    ps.rtx_nack_cnt.fetch_add(1, std::memory_order_relaxed);
                    send_window_chunks(slot_idx, ps, ep, op, w, done_mask);
                    w.sent_at = Clock::now();
                } else if (now - w.sent_at > multi_rtx_timeout()) {
                    ps.rtx_multi_cnt.fetch_add(1, std::memory_order_relaxed);
                    send_window_chunks(slot_idx, ps, ep, op, w);
                    w.sent_at = Clock::now();
                }
            }

            if (slot.acked_wins >= slot.total_wins) {
                if (slot.total_wins > 1U && op.tail_off != kNoTail) {
                    // Lossless tail delivery after all data windows are ACKed!
                    if (slot.small_wid == 0U) {
                        if (enqueue_async_imm(slot_idx, ps, ep, op, /*force_zero_payload=*/true)) {
                            slot.cur_op++;
                            slot.op_ready = false;
                            slot.xfer_active = false;
                            continue;
                        }
                        slot.small_wid = alloc_msg_id(ps);
                        send_small_imm(slot_idx, ps, ep, op, slot.small_wid, /*force_zero_payload=*/true);
                        slot.small_sent_at = Clock::now();
                        return;
                    }
                    if (ps.ack_slots[slot.small_wid & (MSG_SLOTS - 1U)] != slot.small_wid) {
                        if (Clock::now() - slot.small_sent_at > async_rtx_timeout()) {
                            ps.rtx_small_cnt.fetch_add(1, std::memory_order_relaxed);
                            send_small_imm(slot_idx, ps, ep, op, slot.small_wid, /*force_zero_payload=*/true);
                            slot.small_sent_at = Clock::now();
                        }
                        return;
                    }
                }
                slot.cur_op++;
                slot.op_ready = false;
                slot.xfer_active = false;
                slot.small_wid = 0U;
                continue;
            }

            for (auto& w : slot.pipe) {
                if (w.wid != 0U && !w.acked) continue;
                if (slot.next_win_idx >= slot.total_wins) break;
                if (ps.multi_inflight >= MAX_PEER_MULTI_PIPE) break;

                w.wid = alloc_msg_id(ps);
                w.win_start = slot.next_win_idx * StepSlot::WIN_CHUNKS;
                w.win_cnt = std::min<uint32_t>(StepSlot::WIN_CHUNKS, slot.total_chunks - w.win_start);
                w.inline_tail = (slot.total_wins == 1U) && (op.tail_off != kNoTail);
                w.acked = false;
                send_window_chunks(slot_idx, ps, ep, op, w);
                w.sent_at = Clock::now();
                slot.next_win_idx++;
                ps.multi_inflight++;
            }
            return;
        }
    }

    bool ensure_init(ControlStar& ctrl, int rank, int nr) {
        std::lock_guard<std::mutex> lk(init_mu);
        if (initialized) {
            check(rank == my_rank && nr == world_nr, "rank/nr mismatch across fabrics");
            return true;
        }
        check(nr >= 2 && nr <= MAX_NR && rank >= 0 && rank < nr, "supported TP width 2..4");

        if (tmr_ctx_open(&ctx) != 0 || !ctx || ctx->num_ports < uint32_t(nr)) {
            fprintf(stderr, "[Thor TMR TP4 r%d] tmr_ctx_open failed (ports=%u, need>=%d)\n",
                    rank, ctx ? ctx->num_ports : 0U, nr);
            return false;
        }

        my_rank = rank;
        world_nr = nr;
        n_peers = nr - 1;
        peer_to_slot.fill(-1);
        slot_to_peer.fill(-1);

        int s = 0;
        for (int p = 0; p < nr; ++p) {
            if (p == rank) continue;
            peer_to_slot[p] = s;
            slot_to_peer[s] = p;
            peers[s].peer_rank = p;
            peers[s].port = uint32_t(p);  // Bijective K_4: my port p <-> peer p's port rank
            peers[s].tx_cpu = 8 + s;      // Cores 8, 9, 10
            peers[s].rx_cpu = 11 + s;     // Cores 11, 12, 13
            s++;
        }

        // Exchange all ranks' 4 port MACs via the TCP bootstrap star.
        uint8_t my_macs[TMR_MAX_RAILS][6]{};
        for (uint32_t p = 0; p < TMR_MAX_RAILS; ++p) {
            memcpy(my_macs[p], ctx->ports[p].local_mac, 6);
        }
        uint8_t all_macs[MAX_NR][TMR_MAX_RAILS][6]{};
        check(ctrl.allgather(my_macs, all_macs, sizeof(my_macs)), "tmr mac allgather");

        // Initialize hardware queues on our active peer ports p != rank.
        for (int k = 0; k < n_peers; ++k) {
            const uint32_t port = peers[k].port;
            const int peer = peers[k].peer_rank;
            check(ctx->ports[port].present && ctx->ports[port].link_up, "tmr optical port link down");
            check(tmr_port_init_queues(ctx, port, all_macs[peer][rank]) == 0, "tmr_port_init_queues");
        }

        // Allocate single pinned DMA MR holding per-peer RX bounce rings and TX scratch rings.
        const size_t bounce_bytes = size_t(n_peers) * RX_SLOTS * kSlotStride;
        const size_t scratch_bytes = size_t(n_peers) * TX_SCRATCH_SLOTS * kSlotStride;
        tx_scratch_off = bounce_bytes;
        check(tmr_mr_alloc(ctx, bounce_bytes + scratch_bytes + 4096U, &mr) == 0 && mr, "tmr_mr_alloc");
        rx_bounce = static_cast<uint8_t*>(mr->va);
        tx_scratch = rx_bounce + tx_scratch_off;

        for (int k = 0; k < n_peers; ++k) {
            const uint32_t port = peers[k].port;
            const uint64_t base_iova = mr->iova[port] + uint64_t(k) * RX_SLOTS * kSlotStride;
            tmr_data_post_rx_ddp(&ctx->ports[port].data_q, base_iova, RX_SLOTS, kSlotStride);
            tmr_data_ring_rx_doorbell(&ctx->ports[port].data_q);
            peers[k].tx_sent_total = 0;
            peers[k].tx_credit_limit = RX_SLOTS;
            peers[k].rx_posted_total = RX_SLOTS;
        }

        // Launch dedicated lock-free RX and TX PMD threads for each peer.
        std::atomic<int> started{0};
        for (int k = 0; k < n_peers; ++k) {
            peers[k].rx_thread = std::thread([this, k, &started] {
                PeerWorkerState& ps = peers[k];
                const int tid = int(syscall(SYS_gettid));
                progress_tid_add(tid);
                cpu_set_t cpus;
                CPU_ZERO(&cpus);
                CPU_SET(ps.rx_cpu, &cpus);
                pthread_setaffinity_np(pthread_self(), sizeof(cpus), &cpus);
                progress_cpu_add(ps.rx_cpu);
                started.fetch_add(1, std::memory_order_release);

                struct tmr_pmd_port* pp = &ctx->ports[ps.port];
                struct tmr_pmd_queue* dq = &pp->data_q;
                const uint64_t rail_rx_iova = mr->iova[ps.port] + uint64_t(k) * RX_SLOTS * kSlotStride;
                uint8_t* rail_rx_va = rx_bounce + size_t(k) * RX_SLOTS * kSlotStride;
                uint32_t next_post_slot = 0;
                uint32_t last_rx_cons = dq->rx_cons;
                uint32_t unreplenished = 0;
                struct tmr_rx_completion comps[64];

                while (!stop_flag.load(std::memory_order_relaxed)) {
                    const int n = tmr_data_poll_rx(dq, comps, 64);
                    const uint32_t consumed = dq->rx_cons - last_rx_cons;
                    last_rx_cons = dq->rx_cons;
                    if (consumed == 0U) {
                        asm volatile("yield" ::: "memory");
                        continue;
                    }

                    ps.rx_busy.store(true, std::memory_order_release);
                    for (int ci = 0; ci < n; ++ci) {
                        const struct tmr_wire_hdr* h = comps[ci].hdr;
                        const uint32_t ring_idx = uint32_t(
                            (reinterpret_cast<const uint8_t*>(h) - dq->rx_hdr_pool) / TMR_CTRL_BUF_STRIDE);
                        if (dq->rx_ring[ring_idx].d3 & MGBE_RDES3_ES_MGBE) {
                            ps.rx_err_cnt.fetch_add(1, std::memory_order_relaxed);
                            __atomic_store_n(&const_cast<struct tmr_wire_hdr*>(h)->magic, 0U, __ATOMIC_RELAXED);
                            continue;
                        }
                        // Wait for Tegra264 MGBE Stream-A header DMA coherency (we clear h->magic=0 after consume
                        // so a ring wrap 4096 packets later can NEVER read a stale header from the previous wrap!).
                        if (__atomic_load_n(&h->magic, __ATOMIC_ACQUIRE) != TMR_WIRE_MAGIC) {
                            const auto hdr_t0 = Clock::now();
                            unsigned hdr_spins = 0;
                            while (__atomic_load_n(&h->magic, __ATOMIC_ACQUIRE) != TMR_WIRE_MAGIC) {
                                if ((++hdr_spins & 255U) == 0U &&
                                    Clock::now() - hdr_t0 > std::chrono::microseconds(500)) {
                                    break;
                                }
                                asm volatile("yield" ::: "memory");
                            }
                            if (__atomic_load_n(&h->magic, __ATOMIC_ACQUIRE) != TMR_WIRE_MAGIC) {
                                ps.rx_err_cnt.fetch_add(1, std::memory_order_relaxed);
                                continue;
                            }
                        }
                        if (h->payload_len < 8U || h->payload_len > kSlotStride) {
                            ps.rx_err_cnt.fetch_add(1, std::memory_order_relaxed);
                            __atomic_store_n(&const_cast<struct tmr_wire_hdr*>(h)->magic, 0U, __ATOMIC_RELAXED);
                            continue;
                        }
                        if (ci + 1 < n) {
                            const uint32_t nidx = uint32_t(
                                (reinterpret_cast<const uint8_t*>(comps[ci + 1].hdr) - dq->rx_hdr_pool) /
                                TMR_CTRL_BUF_STRIDE);
                            __builtin_prefetch(rail_rx_va + size_t(nidx & (RX_SLOTS - 1U)) * kSlotStride, 0, 1);
                        }
                        // Copy immutable header fields locally, then clear h->magic immediately after Stream-B check.
                        const struct tmr_wire_hdr hcopy = *h;
                        __atomic_store_n(&const_cast<struct tmr_wire_hdr*>(h)->magic, 0U, __ATOMIC_RELEASE);
                        h = &hcopy;
                        const uint32_t wire_pl = h->payload_len;
                        const uint32_t slot = ring_idx & (RX_SLOTS - 1U);
                        uint8_t* payload = rail_rx_va + size_t(slot) * kSlotStride;

                        // Wait for Tegra264 MGBE VDMA Stream-B trailing 8-byte DMA completion tag.
                        // Real 500 us deadline (checked every 256 spins) so Stream-B lag under GPU DRAM load
                        // completes cleanly while corrupted/truncated frames never stall the RX ring.
                        uint64_t* tag_ptr = reinterpret_cast<uint64_t*>(payload + wire_pl - 8U);
                        const uint64_t want_tag = kDmaTagHi | uint64_t(h->pad);
                        if (__atomic_load_n(tag_ptr, __ATOMIC_ACQUIRE) != want_tag) {
                            const auto tag_t0 = Clock::now();
                            unsigned tag_spins = 0;
                            while (__atomic_load_n(tag_ptr, __ATOMIC_ACQUIRE) != want_tag) {
                                if ((++tag_spins & 255U) == 0U &&
                                    Clock::now() - tag_t0 > std::chrono::microseconds(500)) {
                                    break;
                                }
                                asm volatile("yield" ::: "memory");
                            }
                        }
                        const uint64_t got_tag = __atomic_load_n(tag_ptr, __ATOMIC_ACQUIRE);
                        if (got_tag != want_tag) {
                            const uint64_t n_tmo = ps.rx_tag_tmo_cnt.fetch_add(1, std::memory_order_relaxed);
                            if (n_tmo < 5U) {
                                fprintf(stderr,
                                        "[Thor TMR TP4 r%d<-p%d] tag_tmo #%llu: op=%u wid=%u hlen=%u clen=%u slot=%u want=%016llx got=%016llx\n",
                                        my_rank, ps.peer_rank, static_cast<unsigned long long>(n_tmo),
                                        unsigned(h->opcode), h->msg_id, h->payload_len, comps[ci].payload_len,
                                        slot, static_cast<unsigned long long>(want_tag),
                                        static_cast<unsigned long long>(got_tag));
                            }
                            continue;
                        }
                        asm volatile("dmb oshld" ::: "memory");
                        __atomic_store_n(tag_ptr, 0ULL, __ATOMIC_RELAXED);

                        // Exact zero-drift MAC-CRC drop credit accounting:
                        // Every TX packet increments h->pad (tx_gen) by 1. On our dedicated FIFO optical link,
                        // a gap (delta - 1) > 0 means (delta - 1) packets were dropped at the MAC before consuming
                        // an RX descriptor -> add (delta - 1) to rx_posted_total so credits NEVER leak or stall!
                        if (ps.has_rx_gen) {
                            const uint16_t delta = uint16_t(h->pad - ps.last_rx_gen);
                            if (delta > 1U && delta < 512U) {
                                ps.rx_posted_total += uint64_t(delta - 1U);
                            }
                        }
                        ps.last_rx_gen = h->pad;
                        ps.has_rx_gen = true;

                        uint32_t data_len = wire_pl - 8U;
                        if (h->flags & kFabPadded) {
                            if (wire_pl < 12U) continue;
                            data_len = *reinterpret_cast<const uint32_t*>(payload + wire_pl - 12U);
                            if (data_len > wire_pl - 12U) continue;
                        }

                        if (h->opcode == TMR_OP_CREDIT) {
                            // Peer TX credit resync probe (sent only after TX ring empty + 2000 us wire drain):
                            // advance ps.rx_posted_total to the synchronized baseline so all subsequent ACKs/credits match!
                            const uint64_t avail = (RX_SLOTS > unreplenished + 256U)
                                                       ? uint64_t(RX_SLOTS - unreplenished - 256U)
                                                       : 0ULL;
                            const uint64_t synced = std::max<uint64_t>(ps.rx_posted_total, h->remote_off + avail);
                            ps.rx_posted_total = synced;
                            struct tmr_wire_hdr cred{};
                            cred.opcode = TMR_OP_CREDIT;
                            cred.rail_id = uint8_t(ps.port);
                            cred.remote_off = synced;
                            tmr_ctrl_send(pp, &cred);
                            continue;
                        }

                        const uint32_t fid = h->rkey & 0xFFFFU;
                        const uint64_t remote_off = h->remote_off & 0x0000FFFFFFFFFFFFULL;
                        const uint32_t exp_ck32 = (h->rkey >> 16) | (uint32_t(h->remote_off >> 48) << 16);
                        if (fid >= MAX_FABRICS) continue;
                        char* base = regions[fid].load(std::memory_order_acquire);
                        if (!base) continue;
                        const bool is_reg = region_registered[fid].load(std::memory_order_relaxed);

                        if (h->opcode == TMR_OP_IMM_DATA && h->msg_id == 0U) {
                            if (data_len > 0U && !(h->flags & kFabZeroPayload)) {
                                if (__builtin_expect(copy_and_cksum32(base + remote_off, payload, data_len) != exp_ck32, 0)) {
                                    const auto ooo_t0 = Clock::now();
                                    bool ok_ck = false;
                                    while (Clock::now() - ooo_t0 <= std::chrono::microseconds(500)) {
                                        asm volatile("yield" ::: "memory");
                                        if (cksum32(payload, data_len) == exp_ck32) { ok_ck = true; break; }
                                    }
                                    if (!ok_ck) { ps.rx_err_cnt.fetch_add(1, std::memory_order_relaxed); continue; }
                                    ps.rx_axi_ooo_cnt.fetch_add(1, std::memory_order_relaxed);
                                    memcpy(base + remote_off, payload, data_len);
                                }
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
                            continue;
                        }

                        if (h->opcode == TMR_OP_WRITE_DATA || h->opcode == TMR_OP_IMM_DATA) {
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
                                if (__builtin_expect(copy_and_cksum32(base + remote_off, payload, data_len) != exp_ck32, 0)) {
                                    // Tegra264 MGBE Stream-B AXI out-of-order DMA completion: trailing tag landed before
                                    // an earlier 64B cache line. Spin-yield until Stream-B DMA settles (~1-3 us), else drop for NACK.
                                    const auto ooo_t0 = Clock::now();
                                    bool ok_ck = false;
                                    while (Clock::now() - ooo_t0 <= std::chrono::microseconds(500)) {
                                        asm volatile("yield" ::: "memory");
                                        if (cksum32(payload, data_len) == exp_ck32) {
                                            ok_ck = true;
                                            break;
                                        }
                                    }
                                    if (!ok_ck) {
                                        ps.rx_err_cnt.fetch_add(1, std::memory_order_relaxed);
                                        continue;
                                    }
                                    ps.rx_axi_ooo_cnt.fetch_add(1, std::memory_order_relaxed);
                                    memcpy(base + remote_off, payload, data_len);
                                }
                            }
                            ms.done_mask |= bit;

                            if (ms.done_mask == full) {
                                for (int iw = 0; iw < 4; ++iw) {
                                    if (ps.incomplete_wids[iw] == h->msg_id) ps.incomplete_wids[iw] = 0U;
                                }
                                if (h->flags & kFabHasTail) {
                                    if (is_reg && data_len != 8U) {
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
                        }
                    }
                    ps.rx_busy.store(false, std::memory_order_release);

                    unreplenished += consumed;
                    while (unreplenished >= RX_REFILL_BATCH) {
                        tmr_data_post_rx_ddp(dq, rail_rx_iova + uint64_t(next_post_slot) * kSlotStride,
                                             RX_REFILL_BATCH, kSlotStride);
                        tmr_data_ring_rx_doorbell(dq);
                        next_post_slot = (next_post_slot + RX_REFILL_BATCH) & (RX_SLOTS - 1U);
                        unreplenished -= RX_REFILL_BATCH;
                        ps.rx_posted_total += RX_REFILL_BATCH;

                        struct tmr_wire_hdr cred{};
                        cred.opcode = TMR_OP_CREDIT;
                        cred.rail_id = uint8_t(ps.port);
                        cred.window_pkts = RX_REFILL_BATCH;
                        cred.remote_off = ps.rx_posted_total;
                        tmr_ctrl_send(pp, &cred);
                    }
                }

                progress_cpu_remove(ps.rx_cpu);
                progress_tid_remove(tid);
            });

            peers[k].tx_thread = std::thread([this, k, &started] {
                PeerWorkerState& ps = peers[k];
                const int tid = int(syscall(SYS_gettid));
                progress_tid_add(tid);
                cpu_set_t cpus;
                CPU_ZERO(&cpus);
                CPU_SET(ps.tx_cpu, &cpus);
                pthread_setaffinity_np(pthread_self(), sizeof(cpus), &cpus);
                progress_cpu_add(ps.tx_cpu);
                started.fetch_add(1, std::memory_order_release);

                while (!stop_flag.load(std::memory_order_relaxed)) {
                    poll_ctrl_queue(ps);
                    bool any_pending = false;
                    const uint32_t bound = max_fid_bound.load(std::memory_order_relaxed);
                    for (uint32_t fid = 0; fid < bound; ++fid) {
                        FabricEndpoint* ep = endpoints[fid].load(std::memory_order_acquire);
                        if (!ep || !ep->active.load(std::memory_order_relaxed) ||
                            ep->pending.load(std::memory_order_relaxed) <= 0) {
                            continue;
                        }
                        ps.tx_current_ep.store(ep, std::memory_order_release);
                        if (ep->active.load(std::memory_order_acquire)) {
                            any_pending = true;
                            drive_endpoint_peer(k, ps, ep);
                        }
                        ps.tx_current_ep.store(nullptr, std::memory_order_release);
                    }
                    if (ps.async_inflight > 0U) {
                        service_async_wins(k, ps);
                        any_pending = true;
                    }
                    if (!any_pending) {
                        asm volatile("yield" ::: "memory");
                    }
                }

                progress_cpu_remove(ps.tx_cpu);
                progress_tid_remove(tid);
            });
        }

        while (started.load(std::memory_order_acquire) < n_peers * 2) {
            asm volatile("yield" ::: "memory");
        }
        check(ctrl.barrier(), "tmr workers ready barrier");

        initialized = true;
        fprintf(stderr,
                "[Thor TMR TP4 r%d] Initialized Bijective K_%d Zero-Copy RDMA (%d peers x 25GbE = %d Gbps, "
                "TX=Cores 8..%d, RX=Cores 11..%d, Lock-Free)\n",
                rank, nr, n_peers, n_peers * 25, 7 + n_peers, 10 + n_peers);
        return true;
    }

    uint32_t register_fabric(FabricEndpoint* ep) {
        std::lock_guard<std::mutex> lk(init_mu);
        for (uint32_t fid = 0; fid < MAX_FABRICS; ++fid) {
            if (regions[fid].load(std::memory_order_relaxed) == nullptr) {
                ep->fabric_id = fid;
                region_registered[fid].store(ep->is_registered, std::memory_order_relaxed);
                region_is_bulk[fid].store(ep->is_bulk, std::memory_order_relaxed);
                regions[fid].store(ep->region, std::memory_order_release);
                endpoints[fid].store(ep, std::memory_order_release);
                const uint32_t cur = max_fid_bound.load(std::memory_order_relaxed);
                if (fid + 1U > cur) max_fid_bound.store(fid + 1U, std::memory_order_release);
                return fid;
            }
        }
        check(false, "MAX_FABRICS exceeded");
        return 0;
    }

    void quiesce_endpoint_tx(FabricEndpoint* ep) {
        ep->active.store(false, std::memory_order_seq_cst);
        std::this_thread::sleep_for(std::chrono::microseconds(20));
        for (int k = 0; k < n_peers; ++k) {
            while (peers[k].tx_current_ep.load(std::memory_order_acquire) == ep) {
                asm volatile("yield" ::: "memory");
            }
        }
    }

    void unregister_fabric(FabricEndpoint* ep) {
        std::lock_guard<std::mutex> lk(init_mu);
        ep->active.store(false, std::memory_order_seq_cst);
        const uint32_t fid = ep->fabric_id;
        if (fid < MAX_FABRICS) {
            endpoints[fid].store(nullptr, std::memory_order_seq_cst);
            regions[fid].store(nullptr, std::memory_order_seq_cst);
        }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
        for (int k = 0; k < n_peers; ++k) {
            while (peers[k].tx_current_ep.load(std::memory_order_acquire) == ep) {
                asm volatile("yield" ::: "memory");
            }
            while (peers[k].rx_busy.load(std::memory_order_acquire)) {
                asm volatile("yield" ::: "memory");
            }
        }
    }
};

}  // namespace

struct Fabric::Impl {
    FabricEndpoint ep;
    size_t remote_bytes = 0;
    bool solo = false;
    bool variable = false;
    bool is_bulk = false;
    bool registered = true;
    VLayout layout;
    BulkDev bd{};
    ControlStar ctrl;
    std::mutex enq_mu;
    std::vector<int> scratch_walk;
    std::vector<int> scratch_credit;
};

FabricLive fabric_live() {
    FabricLive v;
    v.fabrics = g_live_fabrics.load();
    v.pinned_bytes = g_live_bytes.load();
    return v;
}

Fabric::~Fabric() { stop_proxy(); }

void Fabric::init(const FabricConfig& cfg) {
    check(!impl_, "duplicate init");
    const int nr = int(cfg.ips.size());
    check(nr >= 1 && nr <= MAX_NR && cfg.rank >= 0 && cfg.rank < nr, "rank/nr out of range (1..4)");
    cfg_ = cfg;
    impl_ = new Impl;
    auto& i = *impl_;
    i.is_bulk = cfg.bulk_bytes > 0;
    i.variable = !i.is_bulk && !cfg.vcap.empty();
    i.solo = (nr == 1);

    size_t send_bytes = 0, recv_bytes = 0, db_bytes = 0;
    if (i.is_bulk) {
        check(!i.solo, "bulk fabric requires nr >= 2");
        check(cfg.bulk_flags > 0 && cfg.bulk_bytes % 8 == 0, "bulk layout");
        const size_t flag_bytes = size_t(cfg.bulk_flags) * size_t(nr) * 16U;
        const size_t aux_db_bytes = size_t(cfg.bulk_flags) * 16U;
        i.ep.region_bytes = (cfg.bulk_bytes + flag_bytes + aux_db_bytes + 64U + 4095U) & ~size_t(4095U);
    } else {
        if (i.variable) {
            check(cfg.vcap.size() == cfg.vdst_k.size(), "variable layout");
            for (size_t c = 0; c < cfg.vcap.size(); ++c) {
                check(cfg.vcap[c] % 8 == 0 && cfg.vdst_k[c] < nr, "variable collective contract");
            }
            i.layout.make(nr, cfg.vcap, cfg.vdst_k);
            cfg_.ncoll = i.layout.ncoll;
            send_bytes = i.layout.send_bytes();
            recv_bytes = i.layout.recv_bytes();
        } else {
            check(cfg.ncoll > 0 && cfg.slot_bytes > 0 && fab_slot_layout(cfg, cfg.ncoll, &dev_), "slot layout");
            dev_.nr = nr;
            dev_.compact = cfg.compact ? 1 : 0;
            send_bytes = 2U * fab_slot_base(dev_, cfg.ncoll);
            recv_bytes = fab_recv_bytes(dev_);
        }
        db_bytes = size_t(cfg_.ncoll) * 8U;
        i.ep.region_bytes = (send_bytes + recv_bytes + db_bytes + 64U + 4095U) & ~size_t(4095U);
    }

    const char* reg_env = std::getenv("THOR_FABRIC_REGISTERED");
    i.registered = (!reg_env || strcmp(reg_env, "0") != 0);
    i.ep.is_registered = i.registered;
    i.ep.is_bulk = i.is_bulk;
    i.ep.nr = nr;

    if (i.registered) {
        void* mem = nullptr;
        const int rc = posix_memalign(&mem, 4096U, i.ep.region_bytes);
        if (rc != 0) errno = rc;
        check(rc == 0 && mem != nullptr, "posix_memalign");
        i.ep.region = static_cast<char*>(mem);
        memset(i.ep.region, 0, i.ep.region_bytes);
        (void)mlock(i.ep.region, i.ep.region_bytes);
        cu(cudaHostRegister(i.ep.region, i.ep.region_bytes, cudaHostRegisterMapped | cudaHostRegisterPortable));
    } else {
        cu(cudaHostAlloc(reinterpret_cast<void**>(&i.ep.region), i.ep.region_bytes,
                         cudaHostAllocMapped | cudaHostAllocPortable));
        memset(i.ep.region, 0, i.ep.region_bytes);
    }

    char* mapped = nullptr;
    cu(cudaHostGetDevicePointer(reinterpret_cast<void**>(&mapped), i.ep.region, 0));
    check(mapped == i.ep.region, "mapped addresses differ");

    if (i.is_bulk) {
        i.bd.bulk = i.ep.region;
        i.bd.flags = reinterpret_cast<unsigned long long*>(i.ep.region + cfg.bulk_bytes);
        i.bd.doorbell = i.bd.flags + size_t(cfg.bulk_flags) * size_t(nr) * 2U;
        i.bd.aux_out = i.bd.doorbell + cfg.bulk_flags;
        i.bd.error = reinterpret_cast<unsigned*>(i.bd.aux_out + cfg.bulk_flags);
        i.bd.rank = cfg.rank;
        i.bd.nr = nr;
        i.bd.nflags = cfg.bulk_flags;
        dev_.recv = i.ep.region;
        dev_.error = i.bd.error;
    } else {
        dev_.send = i.ep.region;
        dev_.recv = i.ep.region + send_bytes;
        dev_.doorbell = reinterpret_cast<unsigned long long*>(dev_.recv + recv_bytes);
        dev_.error = reinterpret_cast<unsigned*>(reinterpret_cast<char*>(dev_.doorbell) + db_bytes);
        dev_.ncoll = cfg_.ncoll;
    }
    dev_.rank = cfg.rank;
    dev_.nr = nr;
    i.ep.error_ptr = dev_.error;
    i.remote_bytes = i.is_bulk ? i.ep.region_bytes : recv_bytes;

    g_live_fabrics++;
    g_live_bytes += long(i.ep.region_bytes);

    if (i.solo) {
        fprintf(stderr, "[Thor TMR TP4 r0 port %d] solo mode (TP=1), %.1f MiB\n",
                cfg.port, i.ep.region_bytes / 1048576.0);
        return;
    }

    const size_t max_ops = std::max<size_t>(256, size_t(cfg_.ncoll) + 16);
    for (int k = 0; k < nr - 1; ++k) {
        i.ep.pq[k].init_ring(max_ops);
    }
    i.scratch_walk.reserve(max_ops);
    i.scratch_credit.reserve(max_ops);

    i.ctrl.connect(cfg_, cfg.port);

    // Verify all ranks agreed on the exact same memory layout contract.
    uint64_t layout_hash = 14695981039346656037ull;
    auto hmix = [&](uint64_t v) {
        layout_hash ^= v;
        layout_hash *= 1099511628211ull;
    };
    for (uint64_t v : {uint64_t(cfg.slot_bytes), uint64_t(cfg.run1), uint64_t(cfg.run2),
                       uint64_t(cfg.run3), uint64_t(cfg.slot_bytes1), uint64_t(cfg.slot_bytes2),
                       uint64_t(cfg.slot_bytes3), uint64_t(cfg.pool), uint64_t(cfg.compact),
                       uint64_t(cfg.bulk_bytes), uint64_t(cfg.bulk_flags)}) {
        hmix(v);
    }
    for (auto v : cfg.vcap) hmix(v);
    for (auto v : cfg.vdst_k) hmix(v);

    uint64_t my_contract[6] = {kMagic, i.remote_bytes, uint64_t(cfg_.ncoll),
                               uint64_t(i.variable), uint64_t(i.is_bulk), layout_hash};
    uint64_t all_contracts[MAX_NR][6]{};
    check(i.ctrl.allgather(my_contract, all_contracts, sizeof(my_contract)), "layout handshake");
    for (int p = 0; p < nr; ++p) {
        check(memcmp(my_contract, all_contracts[p], sizeof(my_contract)) == 0, "peer layout mismatch");
    }

    check(TmrTp4Engine::instance().ensure_init(i.ctrl, cfg.rank, nr), "TMR TP4 engine init");
    TmrTp4Engine::instance().register_fabric(&i.ep);
    check(i.ctrl.barrier(), "fabric register barrier");

    fprintf(stderr, "[Thor TMR TP4 r%d port %d id=%u] nr=%d memory=%s, %.1f MiB\n",
            cfg.rank, cfg.port, i.ep.fabric_id, nr,
            i.registered ? "host_registered_gpu_l2" : "host_alloc_gpu_uncached",
            i.ep.region_bytes / 1048576.0);
}

const VLayout& Fabric::vlayout() const {
    check(impl_ && impl_->variable, "not variable");
    return impl_->layout;
}

VSlotDev Fabric::vslot(int c) const {
    const VLayout& L = vlayout();
    check(c >= 0 && c < L.ncoll, "vslot out of range");
    return L.vslot(c, cfg_.rank, dev_.send, dev_.recv, dev_.doorbell, dev_.error);
}

BulkDev Fabric::bulk_dev() const {
    check(impl_ && impl_->is_bulk, "not bulk");
    return impl_->bd;
}

void Fabric::barrier() {
    check(impl_, "barrier before init");
    if (impl_->solo) return;
    check(impl_->ctrl.barrier(), "barrier");
}

void Fabric::enqueue_step(unsigned long long step, const std::vector<uint32_t>& sizes) {
    enqueue_step(step, sizes, Rs{});
}

void Fabric::enqueue_step(unsigned long long step, const std::vector<uint32_t>& sizes, const Rs& rs) {
    check(impl_ && !impl_->is_bulk && sizes.size() <= size_t(cfg_.ncoll), "enqueue size");
    auto& i = *impl_;
    const int nr = nranks();
    const int me = cfg_.rank;

    if (i.variable) {
        check(!rs.mask && !rs.skip && !rs.p2p && !rs.flat, "variable reduce scatter unsupported");
        for (size_t c = 0; c < sizes.size(); ++c) {
            check(sizes[c] <= i.layout.cap[c] && sizes[c] % 8 == 0, "variable capacity");
        }
    } else {
        for (size_t c = 0; c < sizes.size(); ++c) {
            if (!rs.mask.bit(c)) check(fab_slot_fits(dev_, int(c), sizes[c]), "slot capacity");
        }
    }
    check(!(rs.mask.any() || rs.skip.any()) || size_t(cfg_.ncoll) <= CollMask::kBits, "coll mask range");
    check(!(rs.flat & ~rs.mask) && (!rs.flat || cfg_.sge2), "flat RS contract");
    if (rs.mask) {
        check(int(rs.bytes.size()) == nr && rs.ss % 8 == 0, "reduce scatter shape");
        for (uint32_t b : rs.bytes) {
            check(b % 8 == 0 && (rs.flat ? b <= rs.ss : b + 8 <= rs.ss), "RS slice size");
        }
        for (size_t c = 0; c < sizes.size(); ++c) {
            if (rs.flat.bit(c)) {
                check(rs.ss * size_t(nr) + 8U * size_t(nr) <= fab_slot_stride(dev_, int(c)), "flat RS stride");
            } else if (rs.mask.bit(c)) {
                check(rs.ss * size_t(nr) <= fab_slot_stride(dev_, int(c)), "RS stride");
            }
        }
    }
    check(!(rs.p2p & ~rs.mask) && (!rs.p2p || (rs.peer >= 0 && rs.peer < nr && rs.peer != me)), "p2p peer");
    check(order_error(rs.order, sizes.size()) == nullptr, "collective order");

    if (i.solo) return;

    std::lock_guard<std::mutex> enq_lk(i.enq_mu);
    i.scratch_credit.clear();
    if (dev_.pool) {
        check(!rs.p2p, "pool with p2p");
        i.scratch_walk.clear();
        const size_t n = rs.order.empty() ? sizes.size() : rs.order.size();
        for (size_t k = 0; k < n; ++k) {
            const int c = rs.order.empty() ? int(k) : rs.order[k];
            if (!rs.skip.bit(c)) i.scratch_walk.push_back(c);
        }
        check(fab_pool_credits(dev_, i.scratch_walk, &i.scratch_credit), "pool credit");
    }

    auto& eng = TmrTp4Engine::instance();
    const int par = int(step & 1ULL);
    const size_t recv_base_off = size_t(dev_.recv - i.ep.region);
    const size_t send_base_off = size_t(dev_.send - i.ep.region);
    const size_t limit = rs.order.empty() ? sizes.size() : rs.order.size();

    for (int sidx = 0; sidx < nr - 1; ++sidx) {
        const int peer = eng.slot_to_peer[sidx];
        PeerQueue& pq = i.ep.pq[sidx];
        const uint64_t prod = pq.ring_prod.load(std::memory_order_relaxed);
        while (prod - pq.ring_cons.load(std::memory_order_acquire) >= PeerQueue::RING_CAP) {
            asm volatile("yield" ::: "memory");
        }
        StepSlot& slot = pq.ring[prod & (PeerQueue::RING_CAP - 1U)];
        if (slot.ops.size() < limit) slot.ops.resize(limit);

        uint32_t nops = 0;
        for (size_t k = 0; k < limit; ++k) {
            const int c = rs.order.empty() ? int(k) : rs.order[k];
            if (rs.skip.bit(c)) continue;

            size_t offset = 0, bytes = sizes[c], src_off = 0;
            unsigned long long* local_tail = nullptr;

            if (i.variable) {
                const int vslot_idx = i.layout.slot_of(c, peer, me);
                if (vslot_idx < 0) continue;
                src_off = send_base_off + i.layout.send_at(c, par);
                offset = i.layout.recv_at(c, par, vslot_idx);
            } else {
                const bool is_rs = rs.mask.bit(c);
                const bool is_flat = is_rs && rs.flat.bit(c);
                if (is_rs && rs.p2p.bit(c) && rs.peer != peer) continue;

                const size_t sbase = fab_send_off(dev_, par, c);
                src_off = send_base_off + sbase;
                if (is_rs) {
                    src_off += fab_rs_slice_off(rs.ss, peer);
                    bytes = rs.bytes[peer];
                    if (is_flat) {
                        local_tail = reinterpret_cast<unsigned long long*>(
                            dev_.send + sbase + fab_rs_tail_off(rs.ss, peer, uint32_t(bytes), true, nr));
                    }
                }
                offset = fab_recv_off_at(dev_, par, c, peer, me);
            }

            FlatOp& op = slot.ops[nops++];
            op.db_ptr = dev_.doorbell + c;
            op.db_val = coll_seq(step, c, cfg_.ncoll);
            op.db_exact = false;  // Opposite parity may ring seq(step+1) before all 3 peer TX threads observe seq(step)
            op.local_tail_ptr = local_tail;
            op.n_waits = 0;

            if (!i.scratch_credit.empty() && i.scratch_credit[c] >= 0) {
                const int cr = i.scratch_credit[c];
                const size_t cbytes = rs.mask.bit(cr) ? rs.bytes[me] : sizes[cr];
                op.wait_val = coll_seq(step, cr, cfg_.ncoll);
                op.wait_exact = true;
                for (int q = 0; q < nr; ++q) {
                    if (q == me) continue;
                    op.wait_ptrs[op.n_waits++] = reinterpret_cast<const unsigned long long*>(
                        dev_.recv + fab_recv_off(dev_, par, cr, q) + cbytes);
                }
            }

            op.src_off = src_off;
            op.dst_off = recv_base_off + offset;
            op.bytes = bytes;
            op.tail_off = recv_base_off + offset + bytes;
            op.seq = op.db_val;
            op.sync_ack = false;
            op.noop = false;
        }

        if (nops == 0U) continue;
        slot.num_ops = nops;
        slot.cur_op = 0;
        slot.op_ready = false;
        slot.wait_timer_set = false;
        slot.xfer_active = false;

        i.ep.pending.fetch_add(1, std::memory_order_relaxed);
        pq.ring_prod.store(prod + 1U, std::memory_order_release);
    }
}

void Fabric::enqueue_bulk(BulkJob job) {
    check(impl_ && impl_->is_bulk, "bulk enqueue");
    auto& i = *impl_;
    const int nr = nranks();
    const int me = cfg_.rank;

    check(job.peer == -1 || (job.peer >= 0 && job.peer < nr && job.peer != me), "bulk peer");
    check(job.db >= -1 && job.db < cfg_.bulk_flags &&
          job.wait_flag >= -1 && job.wait_flag < cfg_.bulk_flags &&
          job.post_flag >= -1 && job.post_flag < cfg_.bulk_flags, "bulk flags");
    for (const auto& r : job.ranges) {
        check(r.first % 8 == 0 && r.second % 8 == 0 && r.second > 0 &&
              r.first <= cfg_.bulk_bytes && r.second <= cfg_.bulk_bytes - r.first, "bulk range");
    }

    std::lock_guard<std::mutex> enq_lk(i.enq_mu);
    auto& eng = TmrTp4Engine::instance();
    const unsigned long long* first_db = (job.db >= 0) ? (i.bd.doorbell + job.db) : nullptr;
    const uint64_t first_db_val = job.seq;

    for (int sidx = 0; sidx < nr - 1; ++sidx) {
        const int peer = eng.slot_to_peer[sidx];
        if (!bulk_to(job.peer, peer)) continue;

        PeerQueue& pq = i.ep.pq[sidx];
        const uint64_t prod = pq.ring_prod.load(std::memory_order_relaxed);
        while (prod - pq.ring_cons.load(std::memory_order_acquire) >= PeerQueue::RING_CAP) {
            asm volatile("yield" ::: "memory");
        }
        StepSlot& slot = pq.ring[prod & (PeerQueue::RING_CAP - 1U)];
        const size_t needed = job.ranges.size() + 2U;
        if (slot.ops.size() < needed) slot.ops.resize(needed);

        bool attached_waits = false;
        auto attach_waits = [&](FlatOp& op) {
            op.local_tail_ptr = nullptr;
            if (!attached_waits) {
                op.db_ptr = first_db;
                op.db_val = first_db_val;
                op.db_exact = false;
                op.n_waits = 0;
                if (job.wait_flag >= 0) {
                    op.wait_val = job.wait_min;
                    op.wait_exact = false;
                    if (job.peer >= 0) {
                        op.wait_ptrs[op.n_waits++] = i.bd.flags + (size_t(job.wait_flag) * nr + job.peer) * 2U;
                    } else {
                        for (int q = 0; q < nr; ++q) {
                            if (q == me) continue;
                            op.wait_ptrs[op.n_waits++] = i.bd.flags + (size_t(job.wait_flag) * nr + q) * 2U;
                        }
                    }
                }
                attached_waits = true;
            } else {
                op.db_ptr = nullptr;
                op.db_val = 0;
                op.db_exact = false;
                op.n_waits = 0;
            }
        };

        uint32_t nops = 0;
        for (const auto& r : job.ranges) {
            FlatOp& op = slot.ops[nops++];
            attach_waits(op);
            op.src_off = r.first;
            op.dst_off = r.first;
            op.bytes = r.second;
            op.tail_off = kNoTail;
            op.seq = 0;
            op.sync_ack = true;
            op.noop = false;
        }

        if (job.post_flag >= 0) {
            const size_t flag_off = cfg_.bulk_bytes + (size_t(job.post_flag) * size_t(nr) + size_t(me)) * 16U;
            const size_t aux_src_off = size_t(reinterpret_cast<char*>(i.bd.aux_out + job.post_flag) - i.ep.region);
            FlatOp& op = slot.ops[nops++];
            attach_waits(op);
            // RX writes 8-byte aux at flag_off + 8, issues dmb ishst, then releases val = post_val at flag_off!
            op.src_off = aux_src_off;
            op.dst_off = flag_off + 8U;
            op.bytes = 8U;
            op.tail_off = flag_off;
            op.seq = job.post_val;
            op.sync_ack = true;
            op.noop = false;
        } else if (!attached_waits && (first_db || job.wait_flag >= 0)) {
            FlatOp& op = slot.ops[nops++];
            attach_waits(op);
            op.src_off = 0;
            op.dst_off = 0;
            op.bytes = 0;
            op.tail_off = kNoTail;
            op.seq = 0;
            op.sync_ack = false;
            op.noop = true;
        }

        if (nops == 0U) continue;
        slot.num_ops = nops;
        slot.cur_op = 0;
        slot.op_ready = false;
        slot.wait_timer_set = false;
        slot.xfer_active = false;

        i.ep.pending.fetch_add(1, std::memory_order_relaxed);
        pq.ring_prod.store(prod + 1U, std::memory_order_release);
    }
}

void Fabric::start_proxy() {
    check(impl_, "proxy before init");
    if (impl_->solo) return;
    check(!impl_->ep.active.load(std::memory_order_relaxed), "proxy already active");
    impl_->ep.active.store(true, std::memory_order_release);
}

bool Fabric::wait_proxy_idle(double stall_s) {
    check(impl_, "drain before init");
    if (impl_->solo) return true;
    auto& i = *impl_;
    auto deadline = Clock::now() + std::chrono::duration<double>(stall_s);
    long pending = i.ep.pending.load(std::memory_order_acquire);
    while (pending > 0) {
        if (__atomic_load_n(dev_.error, __ATOMIC_ACQUIRE) != 0U) return false;
        if (Clock::now() > deadline) {
            unsigned zero = 0U;
            __atomic_compare_exchange_n(dev_.error, &zero, kDrainStall, false,
                                        __ATOMIC_RELEASE, __ATOMIC_RELAXED);
            return false;
        }
        asm volatile("yield" ::: "memory");
        const long next = i.ep.pending.load(std::memory_order_acquire);
        if (next < pending) deadline = Clock::now() + std::chrono::duration<double>(stall_s);
        pending = next;
    }
    return true;
}

void Fabric::stop_proxy() {
    if (!impl_ || impl_->solo) return;
    TmrTp4Engine::instance().quiesce_endpoint_tx(&impl_->ep);
}

void Fabric::close() {
    if (!impl_) return;
    auto& i = *impl_;
    if (!i.solo) {
        (void)wait_proxy_idle(60.0);
        stop_proxy();
        (void)i.ctrl.barrier();
        TmrTp4Engine::instance().unregister_fabric(&i.ep);
        i.ctrl.close();
    }
    if (i.registered) {
        cu(cudaHostUnregister(i.ep.region));
        munlock(i.ep.region, i.ep.region_bytes);
        std::free(i.ep.region);
    } else if (i.ep.region) {
        cu(cudaFreeHost(i.ep.region));
    }
    g_live_bytes -= long(i.ep.region_bytes);
    g_live_fabrics--;
    delete impl_;
    impl_ = nullptr;
    dev_ = {};
    cfg_ = {};
}

void Fabric::xtrace_dump(const char*) {}

}  // namespace g6
