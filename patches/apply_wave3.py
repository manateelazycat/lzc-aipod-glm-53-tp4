#!/usr/bin/env python3
"""Apply Wave 3 Thor sm_110a optimizations on rank0 (/home/nvidia/gr8_thor):
1. qo_weights.cuh + g6m4.cu: THOR_QP_CACHE=1 resident partner weight cache (2.115 GiB, pre-warmed once at boot -> 0 MB QpRoll RDMA during serving!).
2. thor_fabric_tmr_tp4.cpp: raise kAsyncRetransmitTimeout (400 -> 2500 us) & kMultiRetransmitTimeout (600 -> 3000 us) to eliminate ~7,900 spurious retransmits.
3. tr3.cuh + k1.cuh: on sm_110a (__CUDA_ARCH__ == 1100), use tr4w_ld128_ef (L1::no_allocate.L2::evict_first) for wide-K4 decode MoE loads.
4. thor_tc05_qo.cuh + prefill-qo-bind.cuh: add PreferredSharedMemoryCarveout=MaxShared + THOR_TC05_QO=2 -> core_tc05_half (M=128 tcgen05 QO over prepass_opt table).
5. dtr_exact_opt.cuh: on sm_110a, use L1::no_allocate.L2::evict_first for dense-trellis o_proj/q_b weight loads in run_groups_xsmem_u4.
"""
from pathlib import Path

ROOT = Path("/home/nvidia/gr8_thor/engine")

# ------------------------------------------------------------------
# 1) thor_fabric_tmr_tp4.cpp: fix spurious retransmit timeouts
# ------------------------------------------------------------------
p = ROOT / "comms/thor_fabric_tmr_tp4.cpp"
s = p.read_text()
old_t1 = "static constexpr auto kAsyncRetransmitTimeout = std::chrono::microseconds(400);"
new_t1 = "static constexpr auto kAsyncRetransmitTimeout = std::chrono::microseconds(2500);"
old_t2 = "static constexpr auto kMultiRetransmitTimeout = std::chrono::microseconds(600);"
new_t2 = "static constexpr auto kMultiRetransmitTimeout = std::chrono::microseconds(3000);"
if old_t1 in s:
    s = s.replace(old_t1, new_t1, 1)
else:
    assert new_t1 in s, "kAsyncRetransmitTimeout not found"
if old_t2 in s:
    s = s.replace(old_t2, new_t2, 1)
else:
    assert new_t2 in s, "kMultiRetransmitTimeout not found"
p.write_text(s)
print("[ok] thor_fabric_tmr_tp4.cpp")

# ------------------------------------------------------------------
# 2) tr3.cuh + k1.cuh: L2::evict_first on sm_110a wide-K4 decode MoE
# ------------------------------------------------------------------
p = ROOT / "kernels/tr3_wide.cuh"
s = p.read_text()
old_p256 = '''__device__ __forceinline__ uint4 tr4w_ld128_p256(const void* p)
{
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}'''
new_p256 = '''__device__ __forceinline__ uint4 tr4w_ld128_p256(const void* p)
{
    uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1100
    asm volatile(
        "{\\n\\t.reg .b64 pol;\\n\\t"
        "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\\n\\t"
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], pol;\\n\\t}"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#else
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#endif
    return v;
}'''
if old_p256 in s:
    s = s.replace(old_p256, new_p256, 1)
    p.write_text(s)
    print("[ok] tr3_wide.cuh (tr4w_ld128_p256 -> L2::evict_first on sm_110a)")
else:
    assert "createpolicy.fractional.L2::evict_first.b64" in s.split("tr4w_ld128_p256")[1][:400], "tr4w_ld128_p256 not found"
    print("[ok] tr3_wide.cuh (already patched)")

# ------------------------------------------------------------------
# 3) dtr_exact_opt.cuh: L2::evict_first for dense-trellis o_proj/q_b loads on sm_110a
# ------------------------------------------------------------------
p = ROOT / "kernels/dtr_exact_opt.cuh"
s = p.read_text()
old_dtr_ld = "for (int u = 0; u < 4; ++u) na[u] = ld.loadw(gb + u * (8 * TB), lane);"
if "dtr_ldw_ef" not in s:
    helper = '''__device__ __forceinline__ u32 dtr_ldw_ef(const uint8_t* tile, int lane)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1100
    u32 v;
    asm volatile(
        "{\\n\\t.reg .b64 pol;\\n\\t"
        "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\\n\\t"
        "ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], pol;\\n\\t}"
        : "=r"(v) : "l"(tile + lane * 4));
    return v;
#else
    return ld_nc(tile + lane * 4);
#endif
}

'''
    anchor = "// Cooperative smem-staged xa loop"
    assert anchor in s, "dtr_exact_opt anchor not found"
    s = s.replace(anchor, helper + anchor, 1)
    s = s.replace("na[u] = ld.loadw(gb + u * (8 * TB), lane);", "na[u] = dtr_ldw_ef(gb + u * (8 * TB), lane);")
    s = s.replace("na[u] = ld.loadw(gb_hi + u * (8 * TB), lane);", "na[u] = dtr_ldw_ef(gb_hi + u * (8 * TB), lane);")
    p.write_text(s)
    print("[ok] dtr_exact_opt.cuh")
else:
    print("[ok] dtr_exact_opt.cuh (already patched)")

# ------------------------------------------------------------------
# 4) thor_tc05_qo.cuh + prefill-qo-bind.cuh: MaxShared carveout + THOR_TC05_QO=2 (core_tc05_half)
# ------------------------------------------------------------------
p = ROOT / "attn/thor_tc05_qo.cuh"
s = p.read_text()
old_en = '''inline int enabled() {
    static int v = -1;
    if (v < 0) {
        const char* e = std::getenv("THOR_TC05_QO");
        v = (e && e[0] == '1') ? 1 : 0;
    }
    return v;
}'''
new_en = '''inline int enabled() {
    static int v = -1;
    if (v < 0) {
        const char* e = std::getenv("THOR_TC05_QO");
        v = (e && e[0]) ? std::atoi(e) : 0;  // 0=off, 1=core_tc05_kv4, 2=core_tc05_half (M=128 over prepass_opt table)
    }
    return v;
}'''
if old_en in s:
    s = s.replace(old_en, new_en, 1)

old_rk = '''    static const bool once =
        cudaFuncSetAttribute(core_tc05_kv4, cudaFuncAttributeMaxDynamicSharedMemorySize, int(QO_KV4_SMEM)) == cudaSuccess;'''
new_rk = '''    static const bool once = []() {
        cudaFuncSetAttribute(core_tc05_kv4, cudaFuncAttributeMaxDynamicSharedMemorySize, int(QO_KV4_SMEM));
        cudaFuncSetAttribute(core_tc05_kv4, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        return true;
    }();'''
if old_rk in s:
    s = s.replace(old_rk, new_rk, 1)

old_rh = '''    static const bool once =
        cudaFuncSetAttribute(core_tc05_half, cudaFuncAttributeMaxDynamicSharedMemorySize, int(QO_TC05_SMEM)) == cudaSuccess;'''
new_rh = '''    static const bool once = []() {
        cudaFuncSetAttribute(core_tc05_half, cudaFuncAttributeMaxDynamicSharedMemorySize, int(QO_TC05_SMEM));
        cudaFuncSetAttribute(core_tc05_half, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        return true;
    }();'''
if old_rh in s:
    s = s.replace(old_rh, new_rh, 1)
p.write_text(s)
print("[ok] thor_tc05_qo.cuh")

p = ROOT / "attn/prefill-qo-bind.cuh"
s = p.read_text()
old_bind = "if (gqob::thor_tc05_qo::enabled() && ga::kv4_fold()) {"
new_bind = "if (gqob::thor_tc05_qo::enabled() == 1 && ga::kv4_fold()) {"
if old_bind in s:
    s = s.replace(old_bind, new_bind, 1)
    p.write_text(s)
    print("[ok] prefill-qo-bind.cuh")
else:
    assert new_bind in s, "prefill-qo-bind hook not found"
    print("[ok] prefill-qo-bind.cuh (already patched)")

# ------------------------------------------------------------------
# 5) qo_weights.cuh + g6m4.cu: THOR_QP_CACHE=1 resident partner weight cache (~2.115 GiB)
# ------------------------------------------------------------------
p = ROOT / "runtime/qo_weights.cuh"
s = p.read_text()
if "p_cache_base" not in s:
    old_struct_end = "    QpWire* wire = nullptr;                  // g6m4: the partner half by RDMA (nullptr = m4sim device copies)\n};"
    new_struct_end = """    QpWire* wire = nullptr;                  // g6m4: the partner half by RDMA (nullptr = m4sim device copies)
    // THOR_QP_CACHE=1: one-time contiguous resident cache of all partner halves (~2.115 GiB, pre-warmed at boot -> 0 MB QpRoll RDMA during serving!)
    bool p_cache_on = false;
    char* p_cache_base = nullptr;
    std::vector<char*> p_cache_ptr;          // per model layer position: non-null once cached
    std::vector<char> p_cache_valid;         // per model layer position: 1 = partner half already populated in p_cache_ptr[i]
};"""
    assert old_struct_end in s, "QpRoll struct end not found"
    s = s.replace(old_struct_end, new_struct_end, 1)

    # Update qp_wire_build signature & add cache hit / fill path
    old_wb_sig = "inline void qp_wire_build(QpRoll& R, QpWire& x, const QpSrc& q, QpW& w, cudaStream_t b)\n{"
    new_wb_sig = """inline void qp_wire_build(QpRoll& R, QpWire& x, int layer_idx, const QpSrc& q, QpW& w, cudaStream_t b)
{
    const int ph = q.partner_half, oh = 1 - ph;
    const QpHalf& o = q.h[oh];
    // Fast path: partner half already cached locally -> ZERO 25GbE RDMA!
    if (R.p_cache_on && layer_idx >= 0 && layer_idx < (int)R.p_cache_valid.size() && R.p_cache_valid[layer_idx])
    {
        if (o.uks)
        {
            void* wuk = (char*)w.uk.data + (size_t)oh * 16 * 192 * 512 * 2;
            void* wuv = (char*)w.uv.data + (size_t)oh * 16 * 256 * 512 * 2;
            kvb_put(wuk, o.uk.p, o.uks, (size_t)16 * 192, b);
            kvb_put(wuv, o.uv.p, o.uvs, (size_t)16 * 256, b);
            qp_put_half_nokvb(w, oh, o.qc.p, o.qs.p, o.oc.p, o.os.p, b, o.qv.p, o.ov.p);
        }
        else qp_put_half(w, oh, o.qc.p, o.qs.p, o.oc.p, o.os.p, o.uk.p, o.uv.p, b, o.qv.p, o.ov.p);
        const char* cp = R.p_cache_ptr[layer_idx];
        if (q.form & 2)
        {
            const char* c_qc = cp;
            const char* c_qs = c_qc + qw::QC;
            const char* c_oc = c_qs + qw::QS;
            const char* c_uk = c_oc + qw::OT;
            const char* c_uv = c_uk + qw::UK;
            const char* c_qv = c_uv + qw::UV;
            const char* c_ov = c_qv + qw::QV;
            qp_put_half(w, ph, c_qc, c_qs, c_oc, nullptr, c_uk, c_uv, b,
                        q.form & 1 ? c_qv : nullptr, c_ov);
        }
        else
        {
            qp_put_half(w, ph, cp + qw::OFF_QC, cp + qw::OFF_QS, cp + qw::OFF_OC, cp + qw::OFF_OS,
                        cp + qw::OFF_UK, cp + qw::OFF_UV, b,
                        q.form & 1 ? cp + qw::OFF_QV : nullptr, q.form & 2 ? cp + qw::OFF_OV : nullptr);
        }
        R.bytes_own += (double)qw::HALF;
        return;
    }"""
    assert old_wb_sig in s, "qp_wire_build signature not found"
    s = s.replace(old_wb_sig, new_wb_sig, 1)

    # Remove duplicate ph, oh, o declarations inside qp_wire_build
    old_dup = "    const long n = x.n++;\n    const int e = qw::entry(n, x.E), ph = q.partner_half, oh = 1 - ph;\n    const unsigned pe = (unsigned)(e << 4) | (unsigned)x.peer;\n    const unsigned long long tg = qw::tag(q.layer, x.S, x.E, x.ctx, q.form);\n    const QpHalf& o = q.h[oh];"
    new_dup = "    const long n = x.n++;\n    const int e = qw::entry(n, x.E);\n    const unsigned pe = (unsigned)(e << 4) | (unsigned)x.peer;\n    const unsigned long long tg = qw::tag(q.layer, x.S, x.E, x.ctx, q.form);"
    assert old_dup in s, "qp_wire_build local decls not found"
    s = s.replace(old_dup, new_dup, 1)

    # Populate p_cache_ptr[layer_idx] from rx right before signaling consumed!
    old_rx = """    qp_put_half(w, ph, rx + qw::OFF_QC, rx + qw::OFF_QS, rx + qw::OFF_OC, rx + qw::OFF_OS, rx + qw::OFF_UK, rx + qw::OFF_UV, b,
                q.form & 1 ? rx + qw::OFF_QV : nullptr, q.form & 2 ? rx + qw::OFF_OV : nullptr);
    R.bytes_partner += (double)qw::HALF;"""
    new_rx = """    qp_put_half(w, ph, rx + qw::OFF_QC, rx + qw::OFF_QS, rx + qw::OFF_OC, rx + qw::OFF_OS, rx + qw::OFF_UK, rx + qw::OFF_UV, b,
                q.form & 1 ? rx + qw::OFF_QV : nullptr, q.form & 2 ? rx + qw::OFF_OV : nullptr);
    if (R.p_cache_on && layer_idx >= 0 && layer_idx < (int)R.p_cache_ptr.size() && R.p_cache_ptr[layer_idx])
    {
        char* cp = R.p_cache_ptr[layer_idx];
        if (q.form & 2)
        {
            G6RT_CK(cudaMemcpyAsync(cp, rx + qw::OFF_QC, qw::QC + qw::QS + qw::OT, cudaMemcpyDefault, b));
            G6RT_CK(cudaMemcpyAsync(cp + qw::QC + qw::QS + qw::OT, rx + qw::OFF_UK, qw::UK + qw::UV + qw::QV + qw::OV, cudaMemcpyDefault, b));
        }
        else
        {
            G6RT_CK(cudaMemcpyAsync(cp, rx, qw::HALF, cudaMemcpyDefault, b));
        }
        R.p_cache_valid[layer_idx] = 1;
    }
    R.bytes_partner += (double)qw::HALF;"""
    assert old_rx in s, "qp_wire_build rx block not found"
    s = s.replace(old_rx, new_rx, 1)

    # Pass layer index `i` from qp_roll_build into qp_wire_build
    old_call = "    if (R.wire) qp_wire_build(R, *R.wire, q, w, b);   // own half from the pack, partner half over the wire fabric"
    new_call = "    if (R.wire) qp_wire_build(R, *R.wire, i, q, w, b);   // own half from the pack, partner half over the wire fabric"
    assert old_call in s, "qp_roll_build call not found"
    s = s.replace(old_call, new_call, 1)

    # Add qp_roll_prewarm_cache right after qp_roll_print
    old_end = "#endif   // G6_NR == 4"
    prewarm_fn = """inline void qp_roll_prewarm_cache(QpRoll& R, const std::vector<char>& qpl, int rank)
{
    const char* env = std::getenv("THOR_QP_CACHE");
    if (!env || env[0] != '1' || !R.wire) return;
    const size_t nl = R.src.size();
    size_t total = 0;
    std::vector<size_t> offs(nl, 0);
    int n_layers = 0;
    for (size_t i = 0; i < nl; ++i)
    {
        if (!qpl[i]) continue;
        offs[i] = total;
        const size_t sz = (R.src[i].form & 2)
            ? (size_t)(qw::QC + qw::QS + qw::OT + qw::UK + qw::UV + qw::QV + qw::OV)
            : (size_t)qw::HALF;
        total += (sz + 255u) & ~size_t(255u);
        ++n_layers;
    }
    if (total == 0) return;
    if (cudaMalloc(&R.p_cache_base, total) != cudaSuccess)
        die("THOR_QP_CACHE=1: failed to allocate " + std::to_string(total / (1024 * 1024)) + " MiB on rank " + std::to_string(rank));
    R.p_cache_ptr.assign(nl, nullptr);
    R.p_cache_valid.assign(nl, 0);
    for (size_t i = 0; i < nl; ++i)
        if (qpl[i]) R.p_cache_ptr[i] = R.p_cache_base + offs[i];
    R.p_cache_on = true;

    struct timespec t0{}, t1{};
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (size_t i = 0; i < nl; ++i)
    {
        if (!qpl[i]) continue;
        qp_roll_build(R, (int)i, R.ss);
    }
    G6RT_CK(cudaStreamSynchronize(R.ss));
    clock_gettime(CLOCK_MONOTONIC, &t1);
    const double ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) * 1e-6;
    R.have.assign(R.S, -1);
    R.builds = 0; R.timed = 0; R.ms = 0; R.bytes_own = 0; R.bytes_partner = 0;
    fprintf(stderr, "# qproll rank %d: THOR_QP_CACHE=1 pre-warmed %d partner layers (%.3f GiB) in %.1f ms (0 MB QpRoll RDMA during serving)\\n",
            rank, n_layers, (double)total / (1024.0 * 1024.0 * 1024.0), ms);
}
#endif   // G6_NR == 4"""
    assert old_end in s, "qo_weights.cuh end not found"
    s = s.replace(old_end, prewarm_fn, 1)
    p.write_text(s)
    print("[ok] qo_weights.cuh")
else:
    print("[ok] qo_weights.cuh (already patched)")

p = ROOT / "runtime/g6m4.cu"
s = p.read_text()
if "qp_roll_prewarm_cache" not in s:
    old_boot = '    boot("prefill lanes built");'
    new_boot = '''    boot("prefill lanes built");
#if G6_NR == 4
    if (qp_roll) qp_roll_prewarm_cache(*qp_roll, qpl, R);
#endif'''
    assert old_boot in s, "g6m4.cu boot prefill lanes built not found"
    s = s.replace(old_boot, new_boot, 1)
    p.write_text(s)
    print("[ok] g6m4.cu")
else:
    print("[ok] g6m4.cu (already patched)")
