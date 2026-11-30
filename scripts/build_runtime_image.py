#!/usr/bin/env python3
"""Build, audit, and export the slim ARM64 runtime Docker image on Thor rank 0 (192.168.1.124)."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path("/home/andy/lzc-aipod-glm-53-tp4")
BUILD_HOST = "nvidia@192.168.1.124"
REMOTE_CTX = "/home/nvidia/glm53_runtime_ctx"
IMAGE_REF = "glm-53-exlr8-k4-tp4:runtime-0.1.1-arm64"
ARCHIVE_NAME = "glm-53-exlr8-k4-tp4-runtime-0.1.1-arm64.tar.gz"


def ssh(cmd: str) -> str:
    r = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", BUILD_HOST, cmd],
        check=True,
        capture_output=True,
        text=True,
    )
    return r.stdout


def main() -> None:
    print("[runtime-img] Preparing build context on Thor rank 0...", flush=True)
    ssh(f"rm -rf {REMOTE_CTX} && mkdir -p {REMOTE_CTX}/bin/lib {REMOTE_CTX}/frontend {REMOTE_CTX}/cuda-libs")

    # Sync runtime scripts, Dockerfile, licenses, and compiled ARM64 binaries
    subprocess.run(
        [
            "rsync", "-az",
            str(ROOT / "runtime/Dockerfile"),
            str(ROOT / "runtime/run.py"),
            str(ROOT / "runtime/healthcheck.py"),
            str(ROOT / "LICENSE"),
            str(ROOT / "NOTICE"),
            f"{BUILD_HOST}:{REMOTE_CTX}/",
        ],
        check=True,
    )
    subprocess.run(
        [
            "rsync", "-az",
            str(ROOT / "gr8_thor/frontend/g6s2shim.py"),
            str(ROOT / "gr8_thor/frontend/wire.py"),
            str(ROOT / "runtime/prepare_header_views.py"),
            f"{BUILD_HOST}:{REMOTE_CTX}/frontend/",
        ],
        check=True,
    )

    # Copy compiled ARM64 binaries and ONLY the minimal CUDA runtime shared libs needed by g6m4-int4
    prep_cmd = f"""
set -euo pipefail
cp /home/nvidia/gr8_thor/bin/g6m4-int4 {REMOTE_CTX}/bin/
cp /home/nvidia/gr8_thor/bin/g6front-rs {REMOTE_CTX}/bin/
cp /home/nvidia/gr8_thor/bin/g6load {REMOTE_CTX}/bin/
cp /home/nvidia/gr8_thor/bin/lib/libgr8knobs.so {REMOTE_CTX}/bin/lib/
cp -L /usr/local/cuda/targets/sbsa-linux/lib/libcublas.so.13 {REMOTE_CTX}/cuda-libs/libcublas.so.13
cp -L /usr/local/cuda/targets/sbsa-linux/lib/libcublasLt.so.13 {REMOTE_CTX}/cuda-libs/libcublasLt.so.13
cp -L /usr/local/cuda/targets/sbsa-linux/lib/libcudart.so.13 {REMOTE_CTX}/cuda-libs/libcudart.so.13
echo nvidia | sudo -S docker tag docker.m.daocloud.io/library/ubuntu:24.04 ubuntu:24.04
ls -lh {REMOTE_CTX}/bin/ {REMOTE_CTX}/cuda-libs/
"""
    print(ssh(prep_cmd), flush=True)

    print(f"[runtime-img] Building {IMAGE_REF} on Thor rank 0...", flush=True)
    build_cmd = f"""
set -euo pipefail
cd {REMOTE_CTX}
echo nvidia | sudo -S docker build --pull=false -t {IMAGE_REF} .
echo "=== IMAGE INSPECT ==="
echo nvidia | sudo -S docker inspect --format '{{{{.Id}}}} {{{{.Size}}}} {{{{.Architecture}}}}' {IMAGE_REF}
echo "=== LAYER AUDIT ==="
echo nvidia | sudo -S docker history --no-trunc --format '{{{{.Size}}}}\t{{{{.CreatedBy}}}}' {IMAGE_REF}
echo "=== CONTAINER LDD & SMOKE AUDIT ==="
echo nvidia | sudo -S docker run --rm --gpus all --entrypoint /bin/sh -v /opt/tmr:/opt/tmr:ro {IMAGE_REF} -c '
  set -e
  test -x /opt/glm-53-exlr8-k4-tp4/bin/g6m4-int4
  test -x /opt/glm-53-exlr8-k4-tp4/bin/g6front-rs
  test -x /opt/glm-53-exlr8-k4-tp4/bin/g6load
  ldd /opt/glm-53-exlr8-k4-tp4/bin/g6m4-int4 | grep -q /opt/tmr/libtmr.so
  ! ldd /opt/glm-53-exlr8-k4-tp4/bin/g6m4-int4 | grep -qi libibverbs
  ! ldd /opt/glm-53-exlr8-k4-tp4/bin/g6m4-int4 | grep -q "not found"
  ! command -v gcc && ! command -v nvcc
  /opt/glm-53-exlr8-k4-tp4/bin/g6m4-int4 --rank 0 --ips x,x,x,x --manifest m --pack p --top-p-cands 99999 2>&1 | grep -q "must be 0..512"
  echo "RUNTIME_AUDIT_PASS"
'
"""
    out = ssh(build_cmd)
    print(out, flush=True)
    assert "RUNTIME_AUDIT_PASS" in out, "Runtime image audit failed"

    inspect_line = ssh(f"echo nvidia | sudo -S docker inspect --format '{{{{.Id}}}} {{{{.Size}}}}' {IMAGE_REF}").strip()
    image_id, unpacked_size = inspect_line.split()
    unpacked_size_int = int(unpacked_size)

    print(f"[runtime-img] Exporting {ARCHIVE_NAME} (imageId={image_id}, unpacked={unpacked_size_int / (1<<20):.1f} MiB)...", flush=True)
    ssh(f"echo nvidia | sudo -S docker save {IMAGE_REF} | gzip -1 > /home/nvidia/{ARCHIVE_NAME}")

    dist_dir = ROOT / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    local_archive = dist_dir / ARCHIVE_NAME
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes", f"{BUILD_HOST}:/home/nvidia/{ARCHIVE_NAME}", str(local_archive)], check=True)

    h = hashlib.sha256()
    with local_archive.open("rb") as f:
        while blk := f.read(16 << 20):
            h.update(blk)
    sha256_hex = h.hexdigest()
    size = local_archive.stat().st_size

    meta = {
        "name": ARCHIVE_NAME,
        "image": IMAGE_REF,
        "imageId": image_id,
        "runtimeImageSha256": image_id.removeprefix("sha256:"),
        "size": size,
        "unpackedSize": unpacked_size_int,
        "sha256": sha256_hex,
    }
    meta_path = ROOT / "work/runtime_image_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[runtime-img] Saved {local_archive} ({size / (1<<20):.1f} MiB, sha256={sha256_hex})", flush=True)


if __name__ == "__main__":
    main()
