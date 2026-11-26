// 4-node GPU-in-the-loop microbenchmark & multi-mode test for thor_fabric_tmr_tp4.cpp.
// Tests: (1) GPU-to-GPU decode all-reduce latency (12 KB .. 96 KB) and prefill bandwidth (512 KB .. 8 MB),
//        (2) VLayout (variable CP fabric), (3) BulkJob (ranges + aux_out + post_flag).
#include "fabric.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace g6;

static std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> v;
    size_t a = 0, b;
    while ((b = s.find(',', a)) != std::string::npos) {
        v.push_back(s.substr(a, b - a));
        a = b + 1;
    }
    if (a < s.size()) v.push_back(s.substr(a));
    return v;
}

__device__ __forceinline__ void st_sys_rel(unsigned long long* p, unsigned long long v) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ unsigned long long ld_sys_acq(const unsigned long long* p) {
    unsigned long long v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__global__ void k_ar_step(FabricDev d, unsigned long long step, uint32_t bytes) {
    const int par = int(step & 1ULL);
    const int c = 0;
    const unsigned long long seq = coll_seq(step, c, d.ncoll);
    char* sslot = d.send + fab_send_off(d, par, c);
    // Write a marker word at start & end of payload
    if (threadIdx.x == 0) {
        *reinterpret_cast<unsigned long long*>(sslot) = seq ^ (unsigned long long)(d.rank + 1);
        if (bytes >= 16) {
            *reinterpret_cast<unsigned long long*>(sslot + bytes - 8) = seq + (unsigned long long)(d.rank + 7);
        }
        st_sys_rel(d.doorbell + c, seq);
        // Wait for all nr-1 peers' tails
        for (int p = 0; p < d.nr; ++p) {
            if (p == d.rank) continue;
            const unsigned long long* tail =
                reinterpret_cast<const unsigned long long*>(d.recv + fab_recv_off(d, par, c, p) + bytes);
            while (ld_sys_acq(tail) != seq) {
                if (*(volatile unsigned*)d.error != 0) return;
            }
        }
    }
}

static void run_vlayout_test(int rank, const std::vector<std::string>& ips, int port) {
    const int nr = int(ips.size());
    FabricConfig cfg;
    cfg.rank = rank;
    cfg.ips = ips;
    cfg.port = port;
    cfg.vcap = {4096, 8192, 2048};
    cfg.vdst_k = {0, 1, 2};  // c0: all-gather, c1: +1, c2: +2
    Fabric f;
    f.init(cfg);
    f.start_proxy();
    const VSlotDev v0 = f.vslot(0), v1 = f.vslot(1), v2 = f.vslot(2);
    const VSlotDev vs[3] = {v0, v1, v2};
    const std::vector<uint32_t> sz = {1024, 4096, 512};
    for (unsigned long long step = 0; step < 16; ++step) {
        const int par = int(step & 1ULL);
        for (int c = 0; c < 3; ++c) {
            auto* p = reinterpret_cast<uint64_t*>(vs[c].send[par]);
            for (uint32_t k = 0; k < sz[c] / 8; ++k) p[k] = (step << 32) ^ (uint64_t(c) << 24) ^ (uint64_t(rank) << 16) ^ k;
        }
        f.enqueue_step(step, sz);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        for (int c = 0; c < 3; ++c) *(volatile unsigned long long*)(vs[c].doorbell) = coll_seq(step, c, 3);
        for (int c = 0; c < 3; ++c) {
            const uint64_t want = coll_seq(step, c, 3);
            for (int j = 0; j < vs[c].nsrc; ++j) {
                const volatile uint64_t* rp = reinterpret_cast<const volatile uint64_t*>(vs[c].recv[par][j]);
                while (rp[sz[c] / 8] != want) {}
                __atomic_thread_fence(__ATOMIC_ACQUIRE);
                const int src = vs[c].src[j];
                for (uint32_t k = 0; k < sz[c] / 8; ++k) {
                    const uint64_t exp = (step << 32) ^ (uint64_t(c) << 24) ^ (uint64_t(src) << 16) ^ k;
                    if (rp[k] != exp) {
                        fprintf(stderr, "VLayout FAIL r%d step %llu c%d src%d k=%u\n", rank, step, c, src, k);
                        exit(1);
                    }
                }
            }
        }
        if (!f.wait_proxy_idle(30)) { fprintf(stderr, "VLayout drain FAIL\n"); exit(1); }
    }
    f.barrier();
    f.close();
    if (rank == 0) printf("VLayout test (nr=%d, 16 steps): PASS\n", nr);
}

static void run_bulk_test(int rank, const std::vector<std::string>& ips, int port) {
    const int nr = int(ips.size());
    FabricConfig cfg;
    cfg.rank = rank;
    cfg.ips = ips;
    cfg.port = port;
    cfg.bulk_bytes = 4 * 1024 * 1024;
    cfg.bulk_flags = 4;
    Fabric f;
    f.init(cfg);
    f.start_proxy();
    BulkDev bd = f.bulk_dev();

    for (unsigned long long it = 1; it <= 8; ++it) {
        // Each rank owns slice [rank * 1MB, (rank+1) * 1MB) and sends it to all peers
        const uint64_t off = uint64_t(rank) * (1024 * 1024);
        const uint32_t len = 512 * 1024;
        auto* buf = reinterpret_cast<uint64_t*>(bd.bulk + off);
        uint64_t csum = 0;
        for (uint32_t k = 0; k < len / 8; ++k) {
            const uint64_t v = (it << 40) ^ (uint64_t(rank) << 32) ^ k;
            buf[k] = v;
            csum ^= v;
        }
        bd.aux_out[0] = csum;
        Fabric::BulkJob job;
        job.db = 0;
        job.seq = it;
        job.ranges = {{off, len}};
        job.post_flag = 0;
        job.post_val = it;
        f.enqueue_bulk(job);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        bd.doorbell[0] = it;

        for (int p = 0; p < nr; ++p) {
            if (p == rank) continue;
            const volatile unsigned long long* fl = bd.flags + (0 * nr + p) * 2;
            while (fl[0] < it) {}
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            const uint64_t got_aux = fl[1];
            const uint64_t* rbuf = reinterpret_cast<const uint64_t*>(bd.bulk + uint64_t(p) * (1024 * 1024));
            uint64_t rsum = 0;
            for (uint32_t k = 0; k < len / 8; ++k) {
                const uint64_t exp = (it << 40) ^ (uint64_t(p) << 32) ^ k;
                if (rbuf[k] != exp) {
                    fprintf(stderr, "Bulk FAIL r%d it=%llu p=%d k=%u\n", rank, it, p, k);
                    exit(1);
                }
                rsum ^= rbuf[k];
            }
            if (rsum != got_aux) {
                fprintf(stderr, "Bulk aux FAIL r%d it=%llu p=%d got=%llx exp=%llx\n",
                        rank, it, p, (unsigned long long)got_aux, (unsigned long long)rsum);
                exit(1);
            }
        }
        if (!f.wait_proxy_idle(30)) { fprintf(stderr, "Bulk drain FAIL\n"); exit(1); }
        f.barrier();
    }
    f.close();
    if (rank == 0) printf("BulkJob test (nr=%d, 8 iters x 512KB + aux_out): PASS\n", nr);
}

int main(int argc, char** argv) {
    int rank = -1, port = 18770;
    std::vector<std::string> ips;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--index") rank = atoi(argv[++i]);
        else if (a == "--ips") ips = split(argv[++i]);
        else if (a == "--port") port = atoi(argv[++i]);
    }
    cudaSetDeviceFlags(cudaDeviceMapHost);
    run_vlayout_test(rank, ips, port);
    run_bulk_test(rank, ips, port + 4);

    // GPU-in-the-loop latency & bandwidth benchmark
    FabricConfig cfg;
    cfg.rank = rank;
    cfg.ips = ips;
    cfg.port = port + 8;
    cfg.ncoll = 1;
    cfg.compact = true;
    cfg.slot_bytes = 8 * 1024 * 1024;
    Fabric f;
    f.init(cfg);
    f.start_proxy();
    FabricDev d = f.dev();
    cudaStream_t st;
    cudaStreamCreate(&st);

    const std::vector<uint32_t> test_sizes = {64, 4096, 12288, 24576, 49152, 98304, 524288, 2097152, 8388608};
    unsigned long long step = 0;
    for (uint32_t sz : test_sizes) {
        const int warmup = (sz <= 98304) ? 50 : 5;
        const int iters = (sz <= 98304) ? 500 : 30;
        for (int w = 0; w < warmup; ++w) {
            f.enqueue_step(step, {sz});
            k_ar_step<<<1, 32, 0, st>>>(d, step, sz);
            step++;
        }
        cudaStreamSynchronize(st);
        f.wait_proxy_idle(30);
        f.barrier();

        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            f.enqueue_step(step, {sz});
            k_ar_step<<<1, 32, 0, st>>>(d, step, sz);
            step++;
        }
        cudaStreamSynchronize(st);
        const auto t1 = std::chrono::steady_clock::now();
        f.wait_proxy_idle(30);
        f.barrier();

        if (rank == 0) {
            const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
            // Each rank sends sz bytes to 3 peers AND receives sz bytes from 3 peers simultaneously (3*sz TX + 3*sz RX)
            const double tx_gbps = (double(sz) * 3.0 * 8.0) / (us * 1e3);
            printf("GPU-AR size=%8u B | avg=%8.2f us | agg_tx=%6.2f Gbps (per-rail=%5.2f Gbps)\n",
                   sz, us, tx_gbps, tx_gbps / 3.0);
        }
    }
    cudaStreamDestroy(st);
    f.close();
    return 0;
}
