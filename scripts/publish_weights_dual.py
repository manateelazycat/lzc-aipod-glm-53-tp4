#!/usr/bin/env python3
"""Resumably dual-publish immutable TP4 GLM-5.3 EXLR8 K4 model weights to HF & ModelScope in parallel."""
from __future__ import annotations

import concurrent.futures
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ.setdefault("MODELSCOPE_UPLOAD_BLOB_CONNECT_TIMEOUT_SECONDS", "300")

ROOT = Path("/home/andy/lzc-aipod-glm-53-tp4")
PAYLOAD = ROOT / "publication/payload/model"
REPO = "manateelazycat/GLM-5.3-EXLR8-K4-Thor-TP4"

sys.path.insert(0, str(ROOT / "scripts"))


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def make_ms_api(interface: str = "enp2s0"):
    import urllib3
    from modelscope_hub import HubApi
    from requests.adapters import HTTPAdapter

    api = HubApi(endpoint="https://modelscope.cn")
    assert api.whoami().username == "manateelazycat"

    class PhysicalAdapter(HTTPAdapter):
        def init_poolmanager(self, *args, **kwargs):
            kwargs["socket_options"] = urllib3.connection.HTTPConnection.default_socket_options + [
                (socket.SOL_SOCKET, socket.SO_BINDTODEVICE, interface.encode() + b"\0")
            ]
            super().init_poolmanager(*args, **kwargs)

    for client in [api.openapi, api.legacy]:
        client._session.trust_env = False
        client._session.mount("https://", PhysicalAdapter(pool_connections=64, pool_maxsize=64))
    return api


def upload_hf(rows: list[dict], batch_size: int = 4) -> dict:
    from huggingface_hub import CommitOperationAdd, HfApi
    from parallel_hf_upload import install_parallel_multipart

    install_parallel_multipart(12, physical_payload=True, interface="enp2s0")
    api = HfApi()
    assert api.whoami()["name"] == "manateelazycat"
    api.create_repo(REPO, private=False, exist_ok=True, repo_type="model")

    # Group by role so each commit is clean, resumable, and fast (~2-3 GiB per commit)
    roles = ["common", "dflash2", "rank0", "rank1", "rank2", "rank3"]
    rev = None
    for role in roles:
        role_rows = [r for r in rows if r["path"].startswith(role + "/")]
        # Check which files are already on HF with matching size
        info = api.model_info(REPO, files_metadata=True)
        remote = {s.rfilename: s.size for s in info.siblings}
        missing = [r for r in role_rows if remote.get(r["path"]) != r["size"]]
        if not missing:
            rev = info.sha
            print(f"[hf] {role}: already up-to-date ({len(role_rows)} files), rev={rev[:12]}", flush=True)
            continue
        # Commit in small chunks so transient network blips never lose >10 min of upload progress
        for idx in range(0, len(missing), batch_size):
            chunk = missing[idx:idx + batch_size]
            ops = [CommitOperationAdd(path_in_repo=r["path"], path_or_fileobj=PAYLOAD / r["path"]) for r in chunk]
            for attempt in range(12):
                try:
                    t0 = time.monotonic()
                    rev = api.create_commit(
                        repo_id=REPO,
                        repo_type="model",
                        operations=ops,
                        commit_message=f"Upload GLM-5.3 EXLR8 K4 TP4 {role} batch {idx // batch_size + 1}",
                    ).oid
                    gb = sum(r["size"] for r in chunk) / (1 << 30)
                    dt = time.monotonic() - t0
                    print(f"[hf] {role} batch {idx // batch_size + 1}: {len(chunk)} files ({gb:.2f} GiB) in {dt:.1f}s -> {rev[:12]}", flush=True)
                    break
                except Exception as exc:
                    print(f"[hf] {role} batch retry {attempt + 1}: {exc}", flush=True)
                    if attempt == 11:
                        raise
                    time.sleep(min(60, 5 * (attempt + 1)))

    final_info = HfApi(token=False).model_info(REPO, revision=rev, files_metadata=True)
    remote = {s.rfilename: s.size for s in final_info.siblings}
    for r in rows:
        assert remote.get(r["path"]) == r["size"], f"HF missing/mismatch {r['path']}"
    rec = {
        "provider": "huggingface",
        "repository": REPO,
        "revision": rev,
        "files": rows,
        "uploaded": True,
        "unix": time.time(),
    }
    save_json(ROOT / "publication/model-huggingface-published.json", rec)
    print(f"[hf] ALL {len(rows)} model files published at {rev}", flush=True)
    return rec


def upload_ms(rows: list[dict]) -> dict:
    api = make_ms_api("enp2s0")
    if not api.repo_exists(REPO, "model"):
        api.create_repo(
            repo_id=REPO,
            repo_type="model",
            visibility="public",
            license="MIT",
            chinese_name="GLM 5.3 EXLR8 K4 Thor TP4",
            description="TP=4 compacted GLM-5.3 744B MoE EXLR8 bit387 (K4/K3) weights, unmodified DFlash2 drafter, and TMR runtime for 4x Jetson AGX Thor",
        )

    roles = ["common", "dflash2", "rank0", "rank1", "rank2", "rank3"]
    for role in roles:
        role_rows = [r for r in rows if r["path"].startswith(role + "/")]
        for attempt in range(6):
            try:
                t0 = time.monotonic()
                api.upload_folder(
                    REPO,
                    "model",
                    PAYLOAD,
                    revision="master",
                    allow_patterns=[r["path"] for r in role_rows],
                    max_workers=8,
                    use_cache=True,
                    disable_tqdm=True,
                    tracker_path=ROOT / f"publication/ms-model-{role}-tracker.json",
                    commit_message=f"Upload GLM-5.3 EXLR8 K4 TP4 {role}",
                )
                gb = sum(r["size"] for r in role_rows) / (1 << 30)
                print(f"[ms] {role}: {len(role_rows)} files ({gb:.2f} GiB) in {time.monotonic() - t0:.1f}s", flush=True)
                break
            except Exception as exc:
                print(f"[ms] {role} retry {attempt + 1}: {exc}", flush=True)
                if attempt == 5:
                    raise
                time.sleep(5 * (attempt + 1))

    rev = subprocess.check_output(
        ["git", "ls-remote", f"https://www.modelscope.cn/{REPO}.git", "refs/heads/master"],
        text=True,
        env={**os.environ, "HTTP_PROXY": "", "HTTPS_PROXY": "", "ALL_PROXY": ""},
    ).split()[0]
    rec = {
        "provider": "modelscope",
        "repository": REPO,
        "revision": rev,
        "files": rows,
        "uploaded": True,
        "unix": time.time(),
    }
    save_json(ROOT / "publication/model-modelscope-published.json", rec)
    print(f"[ms] ALL {len(rows)} model files published at {rev}", flush=True)
    return rec


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-only", action="store_true")
    ap.add_argument("--ms-only", action="store_true")
    ap.add_argument("--hf-batch-size", type=int, default=4)
    args = ap.parse_args()

    meta = json.loads((ROOT / "publication/model-inputs.json").read_text())
    rows = meta["files"]
    print(f"[publish-model] Publishing {len(rows)} files ({meta['totalBytes'] / (1<<30):.2f} GiB) to {REPO} (hf_only={args.hf_only}, ms_only={args.ms_only}, hf_batch={args.hf_batch_size})...", flush=True)
    if args.hf_only:
        upload_hf(rows, batch_size=args.hf_batch_size)
        return
    if args.ms_only:
        upload_ms(rows)
        return
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f_hf = ex.submit(upload_hf, rows, args.hf_batch_size)
        f_ms = ex.submit(upload_ms, rows)
        f_hf.result()
        f_ms.result()
    print("[publish-model] BOTH HF AND MODELSCOPE MODEL WEIGHTS PUBLISHED!", flush=True)


if __name__ == "__main__":
    main()
