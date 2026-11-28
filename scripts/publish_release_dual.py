#!/usr/bin/env python3
"""Dual-publish runtime image, static Go controllers, source archive, and final LPK to HF & ModelScope,
verify every public artifact anonymously by SHA256 from both sources, and lock all manifests."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ.setdefault("MODELSCOPE_UPLOAD_BLOB_CONNECT_TIMEOUT_SECONDS", "300")

ROOT = Path("/home/andy/lzc-aipod-glm-53-tp4")
REPO = "manateelazycat/GLM-5.3-EXLR8-K4-Thor-TP4"
VERSION = "0.1.2"

sys.path.insert(0, str(ROOT / "scripts"))


def sha256_file(path: Path) -> tuple[int, str]:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while blk := f.read(16 << 20):
            h.update(blk)
    return path.stat().st_size, h.hexdigest()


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
        client._session.mount("https://", PhysicalAdapter(pool_connections=32, pool_maxsize=32))
    return api


def ms_head_rev() -> str:
    return subprocess.check_output(
        ["git", "ls-remote", f"https://www.modelscope.cn/{REPO}.git", "refs/heads/master"],
        text=True,
        env={**os.environ, "HTTP_PROXY": "", "HTTPS_PROXY": "", "ALL_PROXY": ""},
    ).split()[0]


def verify_anonymous_url(url: str, expected_size: int, expected_sha256: str) -> None:
    """Download anonymously (no auth token) and verify exact size + SHA256."""
    opener = urllib.request.build_opener()
    if "modelscope.cn" in url:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, headers={"User-Agent": "glm53-thor-verifier/1.0"})
    h = hashlib.sha256()
    got = 0
    with opener.open(req, timeout=300) as resp:
        assert resp.status == 200, f"HTTP {resp.status} for {url}"
        while blk := resp.read(8 << 20):
            h.update(blk)
            got += len(blk)
    assert got == expected_size, f"Size mismatch for {url}: got {got}, want {expected_size}"
    assert h.hexdigest() == expected_sha256, f"SHA256 mismatch for {url}: got {h.hexdigest()}, want {expected_sha256}"
    print(f"[verify] PASS {url} ({got / (1<<20):.2f} MiB, sha256={expected_sha256[:16]}...)", flush=True)


def dual_upload_files(file_map: dict[str, Path], commit_msg: str) -> tuple[str, str]:
    """Upload {repo_rel_path: local_path} to BOTH HF and ModelScope; return (hf_rev, ms_rev)."""
    from huggingface_hub import CommitOperationAdd, HfApi
    from parallel_hf_upload import install_parallel_multipart

    install_parallel_multipart(8, physical_payload=True, interface="enp2s0")
    hf_api = HfApi()
    assert hf_api.whoami()["name"] == "manateelazycat"
    ops = [CommitOperationAdd(path_in_repo=rel, path_or_fileobj=local) for rel, local in file_map.items()]
    hf_rev = hf_api.create_commit(repo_id=REPO, repo_type="model", operations=ops, commit_message=commit_msg).oid
    print(f"[hf] {commit_msg} -> {hf_rev}", flush=True)

    ms_api = make_ms_api("enp2s0")
    with tempfile.TemporaryDirectory(prefix="ms_pub_") as td:
        stage = Path(td)
        for rel, local in file_map.items():
            dst = stage / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(local, dst) if local.stat().st_dev == stage.stat().st_dev else shutil.copy2(local, dst)
        ms_api.upload_folder(
            REPO,
            "model",
            stage,
            revision="master",
            max_workers=4,
            use_cache=False,
            disable_tqdm=True,
            commit_message=commit_msg,
        )
    ms_rev = ms_head_rev()
    print(f"[ms] {commit_msg} -> {ms_rev}", flush=True)
    return hf_rev, ms_rev


def lock_model_manifest() -> None:
    hf_pub = json.loads((ROOT / "publication/model-huggingface-published.json").read_text())
    ms_pub = json.loads((ROOT / "publication/model-modelscope-published.json").read_text())
    inputs = json.loads((ROOT / "publication/model-inputs.json").read_text())
    hf_rev = hf_pub["revision"]
    ms_rev = ms_pub["revision"]
    assert len(hf_rev) == 40 and len(ms_rev) == 40

    roles = [
        ("common", None),
        ("dflash2", None),
        ("rank0", [0]),
        ("rank1", [1]),
        ("rank2", [2]),
        ("rank3", [3]),
    ]
    models = []
    for role, ranks in roles:
        role_files = []
        for row in inputs["files"]:
            if not row["path"].startswith(role + "/"):
                continue
            rel = row["path"][len(role) + 1:]
            role_files.append({
                "path": rel,
                "remotePath": row["path"],
                "size": row["size"],
                "sha256": row["sha256"],
            })
        entry = {
            "role": role,
            "destination": role,
            "sources": {
                "huggingface": {"repository": REPO, "revision": hf_rev},
                "modelscope": {"repository": REPO, "revision": ms_rev},
            },
            "files": role_files,
        }
        if ranks is not None:
            entry["ranks"] = ranks
        models.append(entry)

    manifest = {
        "schema": "model-host.runtime-model-manifest.v1",
        "integrity": "size-and-sha256",
        "models": models,
    }
    out = ROOT / "internal/lpk/model-manifest.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[lock] Updated {out} (hf={hf_rev[:12]}, ms={ms_rev[:12]}, {len(inputs['files'])} files)", flush=True)


def publish_runtime_and_docs() -> None:
    meta = json.loads((ROOT / "work/runtime_image_meta.json").read_text())
    archive = ROOT / "dist" / meta["name"]
    assert archive.is_file(), f"Missing runtime archive: {archive}"
    sz, sha = sha256_file(archive)
    assert sz == meta["size"] and sha == meta["sha256"]

    remote_rt = f"runtime/{meta['name']}"
    hf_rev, ms_rev = dual_upload_files(
        {
            remote_rt: archive,
            "README.md": ROOT / "README.md",
            "LICENSE": ROOT / "LICENSE",
            "NOTICE": ROOT / "NOTICE",
        },
        f"Publish slim ARM64 runtime image {VERSION} and documentation",
    )

    hf_url = f"https://huggingface.co/{REPO}/resolve/{hf_rev}/{remote_rt}"
    ms_url = f"https://modelscope.cn/models/{REPO}/resolve/{ms_rev}/{remote_rt}"
    verify_anonymous_url(ms_url, sz, sha)
    verify_anonymous_url(hf_url, sz, sha)

    rt_manifest = {
        "name": meta["name"],
        "source": "archive",
        "image": meta["image"],
        "imageId": meta["imageId"],
        "runtimeImageSha256": meta["runtimeImageSha256"],
        "url": ms_url,
        "size": sz,
        "unpackedSize": meta["unpackedSize"],
        "sha256": sha,
        "sources": {
            "huggingface": {"repository": REPO, "revision": hf_rev, "path": remote_rt},
            "modelscope": {"repository": REPO, "revision": ms_rev, "path": remote_rt},
        },
    }
    out = ROOT / "internal/lpk/runtime-image-manifest.json"
    out.write_text(json.dumps(rt_manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[lock] Updated {out} (hf={hf_rev[:12]}, ms={ms_rev[:12]})", flush=True)


def build_and_publish_controllers() -> None:
    dist_ctrl = ROOT / "dist/control"
    dist_ctrl.mkdir(parents=True, exist_ok=True)
    subprocess.run(["make", "test"], cwd=ROOT, check=True)

    info = {}
    for arch in ("amd64", "arm64"):
        out_dir = dist_ctrl / arch
        out_dir.mkdir(parents=True, exist_ok=True)
        bin_path = out_dir / "controller"
        env = {**os.environ, "CGO_ENABLED": "0", "GOOS": "linux", "GOARCH": arch}
        subprocess.run(
            ["go", "build", "-trimpath", "-ldflags=-s -w", "-o", str(bin_path), "./cmd/glm-53-exlr8-k4-tp4-lpk"],
            cwd=ROOT,
            env=env,
            check=True,
        )
        os.chmod(bin_path, 0o755)
        bin_sz, bin_sha = sha256_file(bin_path)
        tar_path = out_dir / f"glm-53-exlr8-k4-tp4-controller-{VERSION}-linux-{arch}.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tf:
            tf.add(bin_path, arcname="bin/controller")
        tar_sz, tar_sha = sha256_file(tar_path)
        info[arch] = {
            "tar_path": tar_path,
            "remote_path": f"control/{arch}/{tar_path.name}",
            "tar_size": tar_sz,
            "tar_sha256": tar_sha,
            "bin_size": bin_sz,
            "bin_sha256": bin_sha,
        }
        print(f"[ctrl] Built {arch}: bin={bin_sz} B ({bin_sha[:12]}), tar={tar_sz} B ({tar_sha[:12]})", flush=True)

    # Also build source archive (excluding dist/, publication/, work/bench/, gr8_thor/bin)
    src_tar = ROOT / f"dist/glm-53-exlr8-k4-tp4-source-{VERSION}.tar.gz"
    include_items = [
        "cmd", "internal", "lpk", "runtime", "scripts", "work/patches",
        "Makefile", "go.mod", "go.sum", "package.yml", "changelog.txt", "en_changelog.txt", "lzc-manifest.yml", "lzc-build.yml",
        "appstore.yml", "README.md", "LICENSE", "NOTICE",
    ]
    with tarfile.open(src_tar, "w:gz") as tf:
        for item in include_items:
            p = ROOT / item
            if p.exists():
                tf.add(p, arcname=item, filter=lambda ti: None if "__pycache__" in ti.name else ti)
    src_sz, src_sha = sha256_file(src_tar)

    hf_rev, ms_rev = dual_upload_files(
        {
            info["amd64"]["remote_path"]: info["amd64"]["tar_path"],
            info["arm64"]["remote_path"]: info["arm64"]["tar_path"],
            f"source/{src_tar.name}": src_tar,
        },
        f"Publish static Go LPK controllers (amd64/arm64) and source archive {VERSION}",
    )

    for arch in ("amd64", "arm64"):
        rem = info[arch]["remote_path"]
        hf_url = f"https://huggingface.co/{REPO}/resolve/{hf_rev}/{rem}"
        ms_url = f"https://modelscope.cn/models/{REPO}/resolve/{ms_rev}/{rem}"
        verify_anonymous_url(ms_url, info[arch]["tar_size"], info[arch]["tar_sha256"])
        verify_anonymous_url(hf_url, info[arch]["tar_size"], info[arch]["tar_sha256"])
        info[arch]["hf_url"] = hf_url
        info[arch]["ms_url"] = ms_url

    verify_anonymous_url(f"https://modelscope.cn/models/{REPO}/resolve/{ms_rev}/source/{src_tar.name}", src_sz, src_sha)
    verify_anonymous_url(f"https://huggingface.co/{REPO}/resolve/{hf_rev}/source/{src_tar.name}", src_sz, src_sha)

    lock_env = f"""CONTROL_RELEASE_READY=true
CONTROL_AMD64_SIZE={info['amd64']['tar_size']}
CONTROL_AMD64_SHA256={info['amd64']['tar_sha256']}
CONTROL_AMD64_BINARY_SIZE={info['amd64']['bin_size']}
CONTROL_AMD64_BINARY_SHA256={info['amd64']['bin_sha256']}
CONTROL_AMD64_MODELSCOPE={info['amd64']['ms_url']}
CONTROL_AMD64_HUGGINGFACE={info['amd64']['hf_url']}
CONTROL_ARM64_SIZE={info['arm64']['tar_size']}
CONTROL_ARM64_SHA256={info['arm64']['tar_sha256']}
CONTROL_ARM64_BINARY_SIZE={info['arm64']['bin_size']}
CONTROL_ARM64_BINARY_SHA256={info['arm64']['bin_sha256']}
CONTROL_ARM64_MODELSCOPE={info['arm64']['ms_url']}
CONTROL_ARM64_HUGGINGFACE={info['arm64']['hf_url']}
"""
    lock_path = ROOT / "lpk/content/control-lock.env"
    lock_path.write_text(lock_env, encoding="utf-8")
    print(f"[lock] Wrote {lock_path} (CONTROL_RELEASE_READY=true)", flush=True)


def build_and_publish_lpk() -> None:
    subprocess.run(["make", "lpk"], cwd=ROOT, check=True)
    lpk_path = ROOT / f"dist/cloud.lazycat.aipod.glm-53-exlr8-k4-tp4-{VERSION}.lpk"
    assert lpk_path.is_file(), f"Missing LPK: {lpk_path}"
    sz, sha = sha256_file(lpk_path)
    remote = f"lpk/{lpk_path.name}"
    hf_rev, ms_rev = dual_upload_files({remote: lpk_path}, f"Publish final LPK {lpk_path.name}")
    hf_url = f"https://huggingface.co/{REPO}/resolve/{hf_rev}/{remote}"
    ms_url = f"https://modelscope.cn/models/{REPO}/resolve/{ms_rev}/{remote}"
    verify_anonymous_url(ms_url, sz, sha)
    verify_anonymous_url(hf_url, sz, sha)
    rec = {
        "lpk": str(lpk_path),
        "size": sz,
        "sha256": sha,
        "huggingface": {"revision": hf_rev, "url": hf_url},
        "modelscope": {"revision": ms_rev, "url": ms_url},
    }
    (ROOT / "publication/lpk-published.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(f"[lpk] FINAL LPK DUAL-PUBLISHED & VERIFIED: {lpk_path} ({sz / 1024:.1f} KiB, sha256={sha})", flush=True)


def main() -> None:
    lock_model_manifest()
    publish_runtime_and_docs()
    build_and_publish_controllers()
    build_and_publish_lpk()
    print("[release] ALL RELEASE ARTIFACTS LOCKED, DUAL-PUBLISHED, AND ANONYMOUSLY VERIFIED!", flush=True)


if __name__ == "__main__":
    main()
