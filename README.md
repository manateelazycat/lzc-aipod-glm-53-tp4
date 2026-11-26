---
license: mit
tags:
  - glm-5.3
  - moe
  - exlr8
  - jetson-agx-thor
  - t5000
  - sm_110a
  - tmr-rdma
  - tp4
  - ai-pod
---

# GLM-5.3 EXLR8 K4 TP4 for 4× NVIDIA Jetson AGX Thor (T5000)

TP=4 optical TMR zero-copy RDMA port of [kindlingai/glm-5.3-exlr8-k4-4x-spark](https://github.com/kindlingai/glm-5.3-exlr8-k4-4x-spark) (`gr8` v1.1.1, GLM-5.3 744B MoE EXLR8 `bit387` K4/K3 profile, `int4` KV, DFlash2 + MTP speculative decoding, `MOE_UNION_CAP=0` pure quality, 442,354 context length, 8 concurrent sessions) engineered for **4× LazyCat AI Pod (NVIDIA Jetson AGX Thor T5000, `sm_110a`)**.

## Hardware & Transport Optimizations

- **TMR Zero-Copy Optical RDMA (`/dev/mgbe_zc`, `/opt/tmr/libtmr.so`)**: Bijective $K_4$ 3×25GbE optical mesh (75 Gbps aggregate per node), lock-free host-pinned TX/RX progress threads pinned to dedicated Neoverse V3AE cores, 25GbE wire-rate nanosecond TX pacing (`THOR_TMR_PACE_NS=2600`), fused single-pass `copy_and_cksum32` payload checksum barrier against Tegra264 MGBE Stream-B AXI out-of-order DMA completion, zero `libibverbs`, zero `mmc_rx_crc_error` / `mmc_rx_fifo_overflow` deltas across all 16 optical ports.
- **Blackwell `sm_110a` 5th-Gen `tcgen05` UMMA & TMEM Accelerators**:
  - `thor_tc05_mx8.cuh`: Native `tcgen05.mma.kind::mxf8f6f4` for dense prefill projections and trellis K4 `o_proj`.
  - `thor_tc05_wt.cuh`: 512-thread 2-tile expert-paired `tcgen05` MXFP8 MoE prefill (`fc1t` with `cp.async.cg` activation overlap + `fc2t` with `FC2T_G_PER_CTA=8`).
  - `thor_tc05_qo.cuh`: Warp-specialized producer/consumer MXFP8 `tcgen05` QO attention (`core_tc05_mxf8_ws`) with fused INT4->MXFP8 prepass and `L2::evict_first`.
  - `thor_tc05_idx.cuh`: Native FP8 E4M3 `tcgen05` N=256 pipelined indexer + exact `context <= 2048` bypass and sort-free top-2048 selection.
  - `THOR_QP_CACHE=1`: Pre-warmed resident pair-owner QO cache (0 MB QpRoll RDMA during serving).
  - `THOR_PF_WIRE_FP8=3` & `THOR_DEC_WIRE_FP8=1`: MXFP8 + 20-bit lossless wire compression across 3×25GbE optical rails.
  - `GR8_ATTN_POSIDX=1`, `GR8_DFL_BODY_I4=1`, `GR8_DFL_HEAD_I4=1`, `THOR_DEC_AVP_TC=1`, `THOR_DTR_WIDE4=1`, `GR8_L2PF=31` (32 MB L2 paced prefetch).

## Repository Contents

- `common/`, `dflash2/`, `rank0/`..`rank3/`: TP=4 compacted GLM-5.3 EXLR8 `bit387` model weights, unmodified DFlash2 drafter, and metadata (780 files, 348.11 GiB, size+SHA256 verified).
- `runtime/glm-53-exlr8-k4-tp4-runtime-0.1.0-arm64.tar.gz`: Slim ARM64 runtime container archive (575.2 MiB; zero compilers, zero PyTorch/vLLM, zero embedded weights).
- `control/amd64/`, `control/arm64/`: Static Go LPK controller binaries (`CGO_ENABLED=0`).
- `source/`: Complete reproducible source archive.
- `lpk/`: Final signed LazyCat AI Pod `.lpk` package (`cloud.lazycat.aipod.glm-53-exlr8-k4-tp4`).

## Upstream Attribution

- Recipe & Benchmark Suite: [kindlingai/glm-5.3-exlr8-k4-4x-spark](https://github.com/kindlingai/glm-5.3-exlr8-k4-4x-spark)
- Inference Engine: [kindlingai/gr8](https://github.com/kindlingai/gr8) (`v1.1.1`)
- Model Weights: [kindlingai/glm-5.3-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/glm-5.3-exlr8-k2-k3-k4) (`9e25c28a2e8808d8b2599d780521fd6af24e7558`)
- DFlash2 Drafter: [incoai/GLM-5.3-DFlash2](https://huggingface.co/incoai/GLM-5.3-DFlash2)

See `LICENSE` and `NOTICE` for license details.
