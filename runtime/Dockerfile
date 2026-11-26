# Slim ARM64 runtime image for GLM-5.3 EXLR8 K4 TP4 over TMR on Jetson AGX Thor (sm_110a).
# Zero compilers, zero PyTorch/vLLM/Triton/Transformers, zero model weights, zero caches.
# Host /opt/tmr and /dev/mgbe_zc are mounted at runtime to guarantee ABI parity with host lzc_mgbe_zc.ko.
FROM ubuntu:24.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      python3 \
      ca-certificates \
      libstdc++6 \
      libgcc-s1 && \
    rm -rf /var/lib/apt/lists/* /var/cache/apt/* /usr/include /usr/src /tmp/*

# Minimal CUDA 13.x runtime libraries required by g6m4-int4 (libcublas.so.13 + libcublasLt.so.13)
COPY cuda-libs/ /usr/local/cuda/lib64/

# Compiled ARM64 engine, Rust HTTP/metrics frontend, Rust loader, and stdlib Python supervisors
COPY bin/g6m4-int4 /opt/glm-53-exlr8-k4-tp4/bin/g6m4-int4
COPY bin/g6front-rs /opt/glm-53-exlr8-k4-tp4/bin/g6front-rs
COPY bin/g6load /opt/glm-53-exlr8-k4-tp4/bin/g6load
COPY bin/lib/libgr8knobs.so /opt/glm-53-exlr8-k4-tp4/lib/libgr8knobs.so
COPY frontend/g6s2shim.py /opt/glm-53-exlr8-k4-tp4/frontend/g6s2shim.py
COPY frontend/wire.py /opt/glm-53-exlr8-k4-tp4/frontend/wire.py
COPY frontend/prepare_header_views.py /opt/glm-53-exlr8-k4-tp4/frontend/prepare_header_views.py
COPY run.py /opt/glm-53-exlr8-k4-tp4/run.py
COPY healthcheck.py /opt/glm-53-exlr8-k4-tp4/healthcheck.py
COPY LICENSE /usr/share/licenses/glm-53-exlr8-k4-tp4/LICENSE
COPY NOTICE /usr/share/licenses/glm-53-exlr8-k4-tp4/NOTICE

RUN chmod 0755 \
      /opt/glm-53-exlr8-k4-tp4/bin/g6m4-int4 \
      /opt/glm-53-exlr8-k4-tp4/bin/g6front-rs \
      /opt/glm-53-exlr8-k4-tp4/bin/g6load \
      /opt/glm-53-exlr8-k4-tp4/run.py \
      /opt/glm-53-exlr8-k4-tp4/healthcheck.py && \
    echo "/opt/tmr" > /etc/ld.so.conf.d/tmr.conf && \
    echo "/usr/local/cuda/lib64" > /etc/ld.so.conf.d/cuda-minimal.conf && \
    echo "/opt/glm-53-exlr8-k4-tp4/lib" > /etc/ld.so.conf.d/gr8.conf && \
    /usr/sbin/ldconfig

ENV PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    LD_LIBRARY_PATH=/opt/tmr:/opt/glm-53-exlr8-k4-tp4/lib:/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/lib/aarch64-linux-gnu:/usr/lib/aarch64-linux-gnu/nvidia:/opt/nvidia/l4t-gpu-libs/openrm:/opt/nvidia/l4t-gpu-libs/nvgpu \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

LABEL org.opencontainers.image.title="GLM 5.3 EXLR8 K4 TP4 Thor Runtime" \
      org.opencontainers.image.version="0.1.0" \
      org.opencontainers.image.source="https://github.com/kindlingai/glm-5.3-exlr8-k4-4x-spark"

ENTRYPOINT ["/usr/bin/python3", "/opt/glm-53-exlr8-k4-tp4/run.py"]
