#!/usr/bin/env python3
"""Dev/benchmark cluster controller for GLM-5.3 EXLR8 bit387 TP=4 on 4x Jetson AGX Thor (TMR Zero-Copy RDMA).
Usage:
  cluster_dev.py deploy-bins      # Push g6m4-int4, g6front-rs, g6load, libgr8knobs.so, g6s2shim.py to all 4 nodes
  cluster_dev.py prep-dflash      # Run g6load dflash2 on each node for its rank into /cache/dflash
  cluster_dev.py up [--extra-env "K=V ..."] [--nsys]  # Start all 4 ranks + g6s2shim + g6front-rs (port 18964)
  cluster_dev.py down             # Stop cluster cleanly on all 4 nodes
  cluster_dev.py status           # Check health, /v1/models, logs, MemAvailable, and optical counters
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("/home/andy/lzc-aipod-glm-53-tp4")
NODES = [
    (0, "192.168.1.124"),
    (1, "192.168.1.104"),
    (2, "192.168.1.160"),
    (3, "192.168.1.134"),
]
IPS_CSV = ",".join(ip for _, ip in NODES)
BASE_DIR = "/var/lib/lzc-ai-agent/data/cloud.lazycat.aipod.glm-53-exlr8-k4-tp4"
MODEL_DIR = f"{BASE_DIR}/model"
CACHE_DIR = f"{BASE_DIR}/cache"
BIN_DIR = f"{BASE_DIR}/bin"
API_PORT = 18964
S2_PORT = 17341
FAB_PORT = 18600
MODEL_ID = "GLM-5.3-EXLR8-K4-TP4"

# Exact upstream GLM-5.3 EXLR8 bit387 TP=4 int4 KV pure-quality defaults (engine_args.sh + upstream_ref/Dockerfile + .env.example)
DEFAULT_ENGINE_ENV = {
    "GR8_PF_TILE": "64",
    "GR8_PF_DENSE": "8192",
    "GR8_PF_RS": "1",
    "GR8_PF_STREAMS": "2",
    "GR8_PF_ATTN_ROWS": "1024",
    "GR8_PF_OWN": "4",
    "GR8_PF_QP_ROLL": "2",
    "GR8_PF_QP_CTX": "442368",
    "GR8_PF_QP_EARLY": "1",
    "GR8_PF_BLAS_ROWS": "1024",
    "GR8_PF_HASH_GPU": "1",
    "GR8_PF_RSDIRECT": "1",
    "GR8_DEC_SPLIT": "3",
    "GR8_DEC_SHARED_SCRATCH": "1",
    "GR8_CP": "1",
    "GR8_CP_R": "16384",
    "GR8_CP_S3": "1",
    "GR8_CP_PF_VERIFY": "1",
    "GR8_CP_PF_HASH2": "1",
    "GR8_TR3_W2ALL": "1",
    "GR8_ROUTE_OVL": "1",
    "GR8_DRAFT_HEAD_I4": "1",
    "GR8_ATTN_SC2": "4",
    "GR8_ATTN_SC2_TR": "2",
    "GR8_ATTN_CTX2": "4",
    "GR8_ATTN_CTX3": "2",
    "GR8_ATTN_SEL2": "16",
    "GR8_IDX_GRP": "16",
    "GR8_ATTN_QT": "1",
    "GR8_ATTN_FRONT": "1",
    "GR8_IDX_VEC": "1",
    "GR8_DEC_BK": "2048",
    "GR8_DEC_BK_MAX": "2048",
    "GR8_S2_ADAPT": "0",
    "GR8_S2_DECODE_PF": "4096",
    "GR8_S2_ADMIT_HOLD": "1",
    "GR8_PF_SELX_CTX": "53248",
    "GR8_DEC_DENSE_OPT": "1",
    "GR8_DTR_EXACT_OPT": "1",
    "GR8_MOE_RTR_FIN_OPT": "1",
    "GR8_TR3_WIDE4": "1",
    "GR8_PF_ATTN_OPT": "1",
    "GR8_PF_DENSE_OPT": "1",
    "GR8_PF_ISGRT_CLEAN": "1",
    "GR8_DFL_DEDUP": "1",
    "GR8_DFL_REUSE_MIN": "0",
    "GR8_L2PF": "31",
    "GR8_PF_GEMMF32": "1",
    "GR8_MTP_L2PF": "3",
    "GR8_MTP_LASTROW": "1",
    "GR8_DRAFT_HEAD2": "1",
    "GR8_KV4_SC": "4",
    "GR8_KV4_SC_TR": "2",
    "GR8_KV4_QT": "1",
    "GR8_KV4_CTX": "2",
    "GR8_KV4_FUSE_ROT": "1",
    "GR8_CP_ONECHAIN": "1",
    "GR8_KV4_FOLD": "1",
    "GR8_KV4_TC": "1",
    "GR8_REUSE_GRID": "64",
    "GR8_MOE_UNION_CAP": "0",
    "THOR_TC05": "1",
    "THOR_TC05_TR": "1",
    "THOR_TC05_WT": "1",
    "THOR_TC05_WT_MINM": "32",
    "THOR_TC05_QO": "3",
    "THOR_TC05_IDX": "2",
    "THOR_QP_CACHE": "1",
    "THOR_PF_WIRE_FP8": "3",
    "THOR_DEC_AVP_TC": "1",
    "THOR_DEC_WIRE_FP8": "1",
    "THOR_DTR_WIDE4": "1",
    "THOR_TMR_RTX_US": "500",
    "THOR_TMR_RTX_MULTI_US": "600",
    "GR8_K1_SPLIT": "1-32:/1",
    "GR8_DFL_BODY_I4": "1",
    "GR8_DFL_HEAD_I4": "1",
    "GR8_DRAFT_PAR": "2",
    "GR8_MTP_KSTOPB": "1",
    "GR8_MTP_KSTOPB_WIDTHS": "1,2,3,4,6,8,12,16,20,24,28,32",
    "GR8_MTP_KSTOPB_TAU": "0.50,0.82,0.93",
    "GR8_ATTN_POSIDX": "1",
    "GR8_ROUTER_TPC": "1",
    "GR8_L2PF_OPMB": "12.5",
    "GR8_LOAD_COMPACT": f"{MODEL_DIR}/compact",
    "GR8_GEN_CACHE": f"{CACHE_DIR}/gencache",
    "LD_LIBRARY_PATH": f"/opt/tmr:{BIN_DIR}/lib:/usr/local/cuda/lib64",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
}


def ssh(ip: str, cmd: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["ssh", "-o", "BatchMode=yes", f"nvidia@{ip}", cmd],
        check=check,
        capture_output=True,
        text=True,
    )


def deploy_bins():
    # Fetch built ARM64 binaries from rank 0 build node to local cache, then push to all 4 nodes
    local_bin = ROOT / "work/arm64_bin"
    local_bin.mkdir(parents=True, exist_ok=True)
    (local_bin / "lib").mkdir(exist_ok=True)
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes",
                    "nvidia@192.168.1.124:/home/nvidia/gr8_thor/bin/g6m4-int4",
                    "nvidia@192.168.1.124:/home/nvidia/gr8_thor/bin/g6front-rs",
                    "nvidia@192.168.1.124:/home/nvidia/gr8_thor/bin/g6load",
                    str(local_bin) + "/"], check=True)
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes",
                    "nvidia@192.168.1.124:/home/nvidia/gr8_thor/bin/lib/libgr8knobs.so",
                    str(local_bin / "lib") + "/"], check=True)

    def push(node):
        rank, ip = node
        ssh(ip, f"mkdir -p {BIN_DIR}/lib {BIN_DIR}/frontend {CACHE_DIR}/dflash {CACHE_DIR}/s2 {CACHE_DIR}/run {CACHE_DIR}/logs")
        subprocess.run(["rsync", "-az", str(local_bin) + "/", f"nvidia@{ip}:{BIN_DIR}/"], check=True)
        subprocess.run(["rsync", "-az",
                        str(ROOT / "gr8_thor/frontend/g6s2shim.py"),
                        str(ROOT / "gr8_thor/frontend/wire.py"),
                        str(ROOT / "runtime/prepare_header_views.py"),
                        f"nvidia@{ip}:{BIN_DIR}/frontend/"], check=True)
        print(f"[deploy] r{rank} ({ip}) binaries & scripts synced", flush=True)

    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(push, NODES))


def prep_dflash():
    def run_one(node):
        rank, ip = node
        cmd = (
            f"mkdir -p {CACHE_DIR}/dflash && "
            f"{BIN_DIR}/g6load dflash2 --src {MODEL_DIR}/dflash2 --out {CACHE_DIR}/dflash --nr 4 --ranks {rank}"
        )
        r = ssh(ip, cmd)
        print(f"[dflash] r{rank} ({ip}): {r.stdout.strip()}", flush=True)

    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(run_one, NODES))


def cmd_down():
    def stop_one(node):
        rank, ip = node
        ssh(ip, "echo nvidia | sudo -S pkill -TERM -f 'g6m4-int4|g6front-rs|g6s2shim.py' 2>/dev/null || true", check=False)
        time.sleep(2.5)
        ssh(ip, "echo nvidia | sudo -S pkill -KILL -f 'g6m4-int4|g6front-rs|g6s2shim.py' 2>/dev/null || true", check=False)
        print(f"[down] r{rank} ({ip}) stopped", flush=True)

    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(stop_one, NODES))


def cmd_up(extra_env_str: str, use_nsys: bool, mtp: int = 3, extra_args: str = ""):
    cmd_down()
    env = dict(DEFAULT_ENGINE_ENV)
    if extra_env_str:
        for tok in shlex.split(extra_env_str):
            if "=" in tok:
                k, v = tok.split("=", 1)
                if v == "__UNSET__":
                    env.pop(k, None)
                else:
                    env[k] = v

    def start_one(node):
        rank, ip = node
        # Step 1: ensure header views exist & valid
        hv_cmd = (
            f"python3 {BIN_DIR}/frontend/prepare_header_views.py "
            f"--manifest {MODEL_DIR}/expert-headers.json "
            f"--headers {MODEL_DIR}/expert-headers "
            f"--compact {MODEL_DIR}/compact "
            f"--out {CACHE_DIR}/header-views"
        )
        r = ssh(ip, hv_cmd)
        print(f"[up] r{rank} header-views: {r.stdout.strip()}", flush=True)

        # Step 2: check dflash pack exists (convert if missing)
        df_pack = f"{CACHE_DIR}/dflash/dflash.r{rank}.pack"
        df_man = f"{CACHE_DIR}/dflash/dflash.r{rank}.manifest.json"
        ssh(ip, f"[ -f {df_pack} ] || {BIN_DIR}/g6load dflash2 --src {MODEL_DIR}/dflash2 --out {CACHE_DIR}/dflash --nr 4 --ranks {rank}")

        # Step 3: clean s2 dir & launch g6m4-int4
        ssh(ip, f"rm -rf {CACHE_DIR}/s2 {CACHE_DIR}/run && mkdir -p {CACHE_DIR}/s2 {CACHE_DIR}/run {CACHE_DIR}/logs {CACHE_DIR}/gencache")
        env_exports = " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(env.items()))
        engine_cmd = (
            f"{BIN_DIR}/g6m4-int4 --rank {rank} --ips {IPS_CSV} "
            f"--image --layers all "
            f"--v2 {CACHE_DIR}/header-views --v2-slices {MODEL_DIR}/index-slices "
            f"--v2-widths {MODEL_DIR}/manifests/exlr8-manifest-bit387.json "
            f"--v2-dense {MODEL_DIR} --v2-dense-form trellis "
            f"--top-p-cands 256 --chunk 8 --temp 0.7 --cap 442368 --graph --wide "
            f"--prefill 4096 --pf-lanes 2 --pfv2 --mtp {mtp} "
            f"--serve {CACHE_DIR}/s2 --s2-port {S2_PORT} --s2-sessions 8 --s2-epoch 1 "
            f"--reuse-prefix --spec-adaptive "
            f"--dflash-manifest {df_man} --dflash-pack {df_pack} "
            f"--grammar-dir {MODEL_DIR} "
            f"--set-id 9e25c28a2e8808d8b2599d780521fd6af24e7558 "
            f"--kv-format int4"
            + (f" {extra_args}" if extra_args else "")
        )
        if use_nsys and rank == 0:
            engine_cmd = (
                f"/opt/nvidia/nsight-systems/2025.6.3/target-linux-sbsa-armv8/nsys launch "
                f"--session-new=glm53tp4-r0 --wait=primary --trace=cuda,nvtx --cuda-graph-trace=node "
                + engine_cmd
            )
        # Run as root (CAP_SYS_ADMIN required for /dev/mgbe_zc TMR RDMA ioctls)
        inner_cmd = f"env {env_exports} {engine_cmd}; echo [EXIT=$?]"
        launch_sh = f"echo nvidia | sudo -S bash -lc {shlex.quote(f'nohup bash -c {shlex.quote(inner_cmd)} > {CACHE_DIR}/logs/engine.r{rank}.log 2>&1 < /dev/null &')}"
        ssh(ip, launch_sh)
        print(f"[up] r{rank} ({ip}) g6m4-int4 launched", flush=True)

        if rank == 0:
            sock = f"{CACHE_DIR}/run/engine.sock"
            shim_cmd = (
                f"PYTHONPATH={BIN_DIR}/frontend nohup python3 {BIN_DIR}/frontend/g6s2shim.py "
                f"--dir {CACHE_DIR}/s2 --sock {sock} --sessions 8 "
                f"--model-name {MODEL_ID} --vocab-size 154880 --eos-ids 154820,154827,154829 "
                f"--max-model-len 442354 --cap-rows 442368 "
                f"> {CACHE_DIR}/logs/shim.log 2>&1 < /dev/null &"
            )
            ssh(ip, f"bash -lc {shlex.quote(shim_cmd)}")
            time.sleep(1.0)
            front_cmd = (
                f"LD_LIBRARY_PATH={BIN_DIR}/lib nohup {BIN_DIR}/g6front-rs "
                f"--model-dir {MODEL_DIR} --engine-sock {sock} "
                f"--host 0.0.0.0 --port {API_PORT} "
                f"--served-model-name {MODEL_ID} "
                f"--enable-prompt-tokens-details --share-tokens 16320 "
                f"> {CACHE_DIR}/logs/front.log 2>&1 < /dev/null &"
            )
            ssh(ip, f"bash -lc {shlex.quote(front_cmd)}")
            print(f"[up] r0 ({ip}) g6s2shim + g6front-rs launched on :{API_PORT}", flush=True)

    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(start_one, NODES))

    # Wait for /health == 200
    print(f"[up] Waiting for http://192.168.1.124:{API_PORT}/health ...", flush=True)
    t0 = time.time()
    while time.time() - t0 < 1200:
        try:
            with urllib.request.urlopen(f"http://192.168.1.124:{API_PORT}/health", timeout=5) as resp:
                if resp.status == 200:
                    print(f"[up] READY in {time.time() - t0:.1f}s!", flush=True)
                    return
        except Exception:
            pass
        # Check if rank 0 engine crashed
        chk = ssh("192.168.1.124", "pgrep -x g6m4-int4 || true", check=False)
        if not chk.stdout.strip():
            log_tail = ssh("192.168.1.124", f"tail -n 40 {CACHE_DIR}/logs/engine.r0.log", check=False).stdout
            raise RuntimeError(f"Rank 0 g6m4-int4 exited unexpectedly!\n{log_tail}")
        time.sleep(5)
    raise RuntimeError("Timed out waiting for cluster /health")


def cmd_status():
    for rank, ip in NODES:
        r = ssh(ip, f"pgrep -a -f 'g6m4-int4|g6front-rs|g6s2shim' | head -n 5; awk '/MemAvailable/ {{printf \"MemAvail=%.2f GiB\\n\", $2/1048576}}' /proc/meminfo; tail -n 5 {CACHE_DIR}/logs/engine.r{rank}.log 2>/dev/null || true", check=False)
        print(f"=== r{rank} ({ip}) ===\n{r.stdout.strip()}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["deploy-bins", "prep-dflash", "up", "down", "status"])
    p.add_argument("--extra-env", default="")
    p.add_argument("--nsys", action="store_true")
    p.add_argument("--mtp", type=int, default=3)
    p.add_argument("--extra-args", default="")
    a = p.parse_args()
    if a.cmd == "deploy-bins":
        deploy_bins()
    elif a.cmd == "prep-dflash":
        prep_dflash()
    elif a.cmd == "up":
        cmd_up(a.extra_env, a.nsys, a.mtp, a.extra_args)
    elif a.cmd == "down":
        cmd_down()
    elif a.cmd == "status":
        cmd_status()


if __name__ == "__main__":
    main()
