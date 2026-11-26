#!/usr/bin/env python3
"""Container supervisor for GLM-5.3 EXLR8 K4 (bit387) TP=4 over TMR on Jetson AGX Thor."""
from pathlib import Path
import ipaddress
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import time

RUNTIME_ROOT = Path("/opt/glm-53-exlr8-k4-tp4")
WORK_DIR = Path("/tmp/glm53-k4-tp4")
DEFAULT_API_PORT = 18964
DEFAULT_S2_PORT = 17341
DEFAULT_FABRIC_PORT = 18600
DEFAULT_SET_ID = "9e25c28a2e8808d8b2599d780521fd6af24e7558"

# Locked pure-quality (MOE_UNION_CAP=0) Thor T5000 + TMR TP=4 engine environment.
# Updated after multi-round T5000 kernel & drafting optimization verification.
ENGINE_BASE_ENV = {
    "GR8_PF_TILE": "64",
    "GR8_PF_DENSE": "8192",
    "GR8_PF_RS": "1",
    "GR8_PF_STREAMS": "2",
    "GR8_PF_ATTN_ROWS": "1024",
    "GR8_PF_OWN": "4",
    "GR8_PF_QP_ROLL": "2",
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
    # Verified Thor T5000 sm_110a tcgen05 + TMR TP=4 + L2 + lossless speculation optimizations (Wave 1-11)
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
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
}


def validate_ip_list(raw: str, expected_len: int, label: str) -> list[str]:
    parts = [x.strip() for x in raw.split(",") if x.strip()]
    if len(parts) != expected_len or len(set(parts)) != expected_len:
        raise ValueError(f"{label} must contain {expected_len} distinct IPv4 addresses")
    for item in parts:
        addr = ipaddress.ip_address(item)
        if addr.version != 4 or not addr.is_private or addr.is_loopback or addr.is_unspecified:
            raise ValueError(f"Invalid private IPv4 address in {label}: {item}")
    return parts


def compute_cap_rows(max_model_len: int) -> int:
    # Align KV pool cap to a multiple of 64 >= max_model_len + 14 (upstream 442354 -> 442368).
    need = max_model_len + 14
    return ((need + 63) // 64) * 64


def mem_available_bytes() -> int:
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    return 0


def ensure_symlink(dst: Path, target: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        if dst.is_symlink() and dst.resolve() == target.resolve():
            return
        if dst.is_dir() and not dst.is_symlink():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    dst.symlink_to(target)


def prepare_model_tree(common_dir: Path, work_dir: Path) -> tuple[Path, Path]:
    """Assemble standard gr8 model-dir layout from flat /common Aria2 files via symlinks."""
    model_dir = work_dir / "model"
    dense_dir = model_dir / "dense"
    slices_dir = model_dir / "index-slices" / "tp4"
    manifests_dir = model_dir / "manifests"
    headers_dir = work_dir / "expert-headers"
    for d in (model_dir, dense_dir, slices_dir, manifests_dir, headers_dir):
        d.mkdir(parents=True, exist_ok=True)

    root_files = (
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
    )
    for name in root_files:
        src = common_dir / name
        if not src.is_file():
            raise FileNotFoundError(f"Missing required common model file: {src}")
        ensure_symlink(model_dir / name, src)

    dense_files = [f"exlr8-dense-{i:03d}.safetensors" for i in range(79)] + ["exlr8-vocab.safetensors"]
    for name in dense_files:
        src = common_dir / name
        if not src.is_file():
            raise FileNotFoundError(f"Missing required dense tensor file: {src}")
        ensure_symlink(dense_dir / name, src)

    manifest_src = common_dir / "exlr8-manifest-bit387.json"
    slices_tar = common_dir / "index-slices-tp4.tar"
    headers_manifest = common_dir / "expert-headers.json"
    headers_tar = common_dir / "expert-headers-tp4.tar"
    for req in (manifest_src, slices_tar, headers_manifest, headers_tar):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required release metadata file: {req}")

    ensure_symlink(manifests_dir / "exlr8-manifest-bit387.json", manifest_src)

    slices_marker = model_dir / "index-slices" / ".unpacked"
    if not slices_marker.is_file():
        with tarfile.open(slices_tar, "r") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                rel = Path(member.name)
                if rel.is_absolute() or ".." in rel.parts or not rel.name.endswith(".safetensors"):
                    continue
                dst_p = model_dir / "index-slices" / rel
                dst_p.parent.mkdir(parents=True, exist_ok=True)
                with tf.extractfile(member) as src_f, open(dst_p, "wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
        slices_marker.write_text("ok\n", encoding="utf-8")

    marker = headers_dir / ".unpacked"
    if not marker.is_file():
        with tarfile.open(headers_tar, "r") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                base = Path(member.name).name
                if not base.endswith(".safetensors"):
                    continue
                with tf.extractfile(member) as src_f, open(headers_dir / base, "wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
        marker.write_text("ok\n", encoding="utf-8")

    return model_dir, headers_dir


def wait_unix_socket(sock_path: Path, proc: subprocess.Popen, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"g6s2shim exited early with code {proc.returncode}")
        if sock_path.exists():
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                    s.settimeout(0.5)
                    s.connect(str(sock_path))
                    return
            except OSError:
                pass
        time.sleep(0.2)
    raise TimeoutError(f"Timed out waiting for Unix socket {sock_path}")


def main() -> int:
    rank = int(os.environ["RANK"])
    if rank not in (0, 1, 2, 3):
        raise ValueError(f"Invalid RANK={rank}; expected 0..3")

    context = int(os.environ.get("CONTEXT", "442354"))
    concurrency = int(os.environ.get("CONCURRENCY", "8"))
    if not (4096 <= context <= 442354):
        raise ValueError(f"Unsupported CONTEXT={context}")
    if not (1 <= concurrency <= 8):
        raise ValueError(f"Unsupported CONCURRENCY={concurrency}")

    cap_rows = compute_cap_rows(context)
    port = int(os.environ.get("PORT", str(DEFAULT_API_PORT)))
    s2_port = int(os.environ.get("S2_PORT", str(DEFAULT_S2_PORT)))
    fabric_port = int(os.environ.get("FABRIC_PORT", str(DEFAULT_FABRIC_PORT)))
    served_name = os.environ.get("SERVED_NAME", "GLM-5.3-EXLR8-K4-TP4").strip()
    ctrl_ips = validate_ip_list(os.environ["FLEET_CTRL_IPS"], 4, "FLEET_CTRL_IPS")

    # Fail closed if host TMR zero-copy transport is missing
    if not Path("/dev/mgbe_zc").exists():
        raise FileNotFoundError("/dev/mgbe_zc is required for TMR zero-copy TP=4 transport")
    if not Path("/opt/tmr/libtmr.so").is_file():
        raise FileNotFoundError("/opt/tmr/libtmr.so is required for TMR zero-copy TP=4 transport")

    common_dir = Path("/common")
    dflash_dir = Path("/dflash2")
    rank_dir = Path("/rank")
    for req_dir in (common_dir, dflash_dir, rank_dir):
        if not req_dir.is_dir():
            raise FileNotFoundError(f"Required mounted model directory missing: {req_dir}")
    for req_df in (dflash_dir / "config.json", dflash_dir / "model.safetensors"):
        if not req_df.is_file():
            raise FileNotFoundError(f"Required DFlash2 artifact missing: {req_df}")

    avail = mem_available_bytes()
    if avail < 100 * (1 << 30):
        raise RuntimeError(
            f"Insufficient available unified memory on rank {rank}: {avail / (1 << 30):.2f} GiB < 100 GiB"
        )

    cache_root = Path("/runtime-cache/cache")
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    for sub in ("dflash", "gencache", "header-views", "s2", "run"):
        (cache_root / sub).mkdir(parents=True, exist_ok=True)

    print(
        json.dumps({
            "stage": "starting",
            "rank": rank,
            "context": context,
            "capRows": cap_rows,
            "concurrency": concurrency,
            "tmrDevice": "/dev/mgbe_zc",
            "tmrLibrary": "/opt/tmr/libtmr.so",
            "fleetCtrlIPs": ctrl_ips,
        }),
        flush=True,
    )

    model_dir, headers_dir = prepare_model_tree(common_dir, WORK_DIR)
    header_views_dir = cache_root / "header-views"
    subprocess.run(
        [
            sys.executable,
            str(RUNTIME_ROOT / "frontend" / "prepare_header_views.py"),
            "--manifest", str(common_dir / "expert-headers.json"),
            "--headers", str(headers_dir),
            "--compact", str(rank_dir),
            "--out", str(header_views_dir),
        ],
        check=True,
    )

    # Prepare per-rank DFlash2 pack once from unmodified upstream DFlash2 weights
    dflash_out = cache_root / "dflash"
    df_pack = dflash_out / f"dflash.r{rank}.pack"
    df_man = dflash_out / f"dflash.r{rank}.manifest.json"
    if not df_pack.is_file() or not df_man.is_file():
        print(f"preparing DFlash2 pack for rank {rank}...", flush=True)
        subprocess.run(
            [
                str(RUNTIME_ROOT / "bin" / "g6load"),
                "dflash2",
                "--src", str(dflash_dir),
                "--out", str(dflash_out),
                "--nr", "4",
                "--ranks", str(rank),
            ],
            check=True,
        )

    s2_dir = WORK_DIR / "s2"
    if s2_dir.exists():
        shutil.rmtree(s2_dir)
    s2_dir.mkdir(parents=True, exist_ok=True)
    engine_sock = WORK_DIR / "engine.sock"
    if engine_sock.exists():
        engine_sock.unlink()

    children: list[tuple[str, subprocess.Popen]] = []
    shutting_down = False

    def terminate_children(sig: int) -> None:
        nonlocal shutting_down
        shutting_down = True
        for _, proc in reversed(children):
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, sig)
                except ProcessLookupError:
                    pass

    def handle_signal(sig: int, _frame) -> None:
        terminate_children(sig)

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    try:
        lib_path = f"/opt/tmr:{RUNTIME_ROOT}/lib:{os.environ.get('LD_LIBRARY_PATH', '')}".rstrip(":")
        if rank == 0:
            shim_env = dict(os.environ)
            shim_env["PYTHONPATH"] = str(RUNTIME_ROOT / "frontend")
            shim_cmd = [
                sys.executable,
                str(RUNTIME_ROOT / "frontend" / "g6s2shim.py"),
                "--dir", str(s2_dir),
                "--sock", str(engine_sock),
                "--sessions", str(concurrency),
                "--model-name", served_name,
                "--vocab-size", "154880",
                "--eos-ids", "154820,154827,154829",
                "--max-model-len", str(context),
                "--cap-rows", str(cap_rows),
            ]
            s_proc = subprocess.Popen(shim_cmd, env=shim_env, start_new_session=True)
            children.append(("g6s2shim", s_proc))
            wait_unix_socket(engine_sock, s_proc, timeout_s=30.0)

            front_env = dict(os.environ)
            front_env["LD_LIBRARY_PATH"] = lib_path
            front_cmd = [
                str(RUNTIME_ROOT / "bin" / "g6front-rs"),
                "--model-dir", str(model_dir),
                "--engine-sock", str(engine_sock),
                "--host", "0.0.0.0",
                "--port", str(port),
                "--served-model-name", served_name,
                "--enable-prompt-tokens-details",
                "--share-tokens", "16320",
            ]
            f_proc = subprocess.Popen(front_cmd, env=front_env, start_new_session=True)
            children.append(("g6front-rs", f_proc))

        print("loading weights onto GPU...", flush=True)
        e_env = dict(os.environ)
        e_env.update(ENGINE_BASE_ENV)
        max_kstopb_w = concurrency * 4
        kstopb_widths = [w for w in (1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 28, 32) if w <= max_kstopb_w]
        e_env["GR8_MTP_KSTOPB_WIDTHS"] = ",".join(str(w) for w in kstopb_widths)
        e_env["GR8_PF_QP_CTX"] = str(cap_rows)
        e_env["GR8_LOAD_COMPACT"] = str(rank_dir)
        e_env["GR8_GEN_CACHE"] = str(cache_root / "gencache")
        e_env["LD_LIBRARY_PATH"] = lib_path

        e_cmd = [
            str(RUNTIME_ROOT / "bin" / "g6m4-int4"),
            "--rank", str(rank),
            "--ips", ",".join(ctrl_ips),
            "--image",
            "--layers", "all",
            "--v2", str(header_views_dir),
            "--v2-slices", str(model_dir / "index-slices"),
            "--v2-widths", str(model_dir / "manifests" / "exlr8-manifest-bit387.json"),
            "--v2-dense", str(model_dir),
            "--v2-dense-form", "trellis",
            "--top-p-cands", "256",
            "--chunk", "8",
            "--temp", "0.7",
            "--cap", str(cap_rows),
            "--graph",
            "--wide",
            "--prefill", "4096",
            "--pf-lanes", "2",
            "--pfv2",
            "--mtp", "3",
            "--serve", str(s2_dir),
            "--s2-port", str(s2_port),
            "--s2-sessions", str(concurrency),
            "--s2-epoch", "1",
            "--reuse-prefix",
            "--spec-adaptive",
            "--dflash-manifest", str(df_man),
            "--dflash-pack", str(df_pack),
            "--grammar-dir", str(model_dir),
            "--set-id", DEFAULT_SET_ID,
            "--kv-format", "int4",
        ]
        e_proc = subprocess.Popen(e_cmd, env=e_env, start_new_session=True)
        children.append(("g6m4-int4", e_proc))

        try:
            cpus = os.sched_getaffinity(0)
            guard_cpus = {c for c in cpus if c < 2}
            if guard_cpus:
                os.sched_setaffinity(0, guard_cpus)
        except OSError:
            pass

        low_since = None
        hard_hits = 0
        exit_code = 0

        while True:
            exited = [(name, p.poll()) for name, p in children if p.poll() is not None]
            if exited:
                name, rc = exited[0]
                if not shutting_down:
                    print(json.dumps({"childExited": name, "code": rc, "rank": rank}), flush=True)
                    exit_code = rc if rc != 0 else 1
                    terminate_children(signal.SIGTERM)
                else:
                    exit_code = rc or 0
                break

            free = mem_available_bytes()
            now = time.monotonic()
            if free < int(1.5 * (1 << 30)):
                low_since = now if low_since is None else low_since
            else:
                low_since = None
            hard_hits = hard_hits + 1 if free < (768 << 20) else 0
            if hard_hits >= 2 or (low_since is not None and (now - low_since) >= 5.0):
                print(json.dumps({"memoryGuard": "stop", "availableBytes": free, "rank": rank}), flush=True)
                exit_code = 137
                terminate_children(signal.SIGTERM)
                break

            time.sleep(1.0)

        deadline = time.monotonic() + 30.0
        for _, proc in reversed(children):
            rem = max(0.5, deadline - time.monotonic())
            try:
                proc.wait(timeout=rem)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
        return exit_code
    except Exception:
        terminate_children(signal.SIGTERM)
        raise


if __name__ == "__main__":
    sys.exit(main())
