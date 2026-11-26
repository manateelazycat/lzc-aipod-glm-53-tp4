#!/usr/bin/env python3
"""High-speed parallel resumable downloader for upstream GLM-5.3 EXLR8 bit387 + DFlash2."""
import hashlib
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path("/home/andy/lzc-aipod-glm-53-tp4")
WEIGHTS_DIR = ROOT / "work/upstream_weights"
EXLR8_DIR = WEIGHTS_DIR / "glm-5.3-exlr8-k2-k3-k4"
DFLASH_DIR = WEIGHTS_DIR / "GLM-5.3-DFlash2"

EXLR8_REPO = "kindlingai/glm-5.3-exlr8-k2-k3-k4"
EXLR8_REV = "9e25c28a2e8808d8b2599d780521fd6af24e7558"
DFLASH_REPO = "incoai/GLM-5.3-DFlash2"
DFLASH_REV = "425aa615ce320caac34400208b30808c8f14f76c"


def load_hf_token() -> str:
    p = Path.home() / ".cache/huggingface/token"
    return p.read_text().strip() if p.exists() else ""


def hf_api_tree(repo: str, rev: str, token: str) -> list[dict]:
    url = f"https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true"
    headers = {"User-Agent": "lzc-aipod-glm53-tp4/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as r:
        return [x for x in json.loads(r.read()) if x.get("type") == "file"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(8 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def download_one(url: str, dest: Path, expected_size: int, expected_sha: str | None, token: str) -> tuple[str, int, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == expected_size:
        if expected_sha:
            # Verify via sidecar or compute
            mark = dest.with_suffix(dest.suffix + ".verified")
            if mark.exists() and mark.read_text().strip() == f"{expected_size}:{expected_sha}":
                return str(dest), expected_size, "cached"
            actual = sha256_file(dest)
            if actual == expected_sha:
                mark.write_text(f"{expected_size}:{expected_sha}\n")
                return str(dest), expected_size, "verified"
            dest.unlink()
        else:
            return str(dest), expected_size, "cached"

    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(8):
        try:
            have = part.stat().st_size if part.exists() else 0
            if have > expected_size:
                part.unlink()
                have = 0
            headers = {"User-Agent": "lzc-aipod-glm53-tp4/1.0"}
            if token:
                headers["Authorization"] = f"Bearer {token}"
            if have > 0:
                headers["Range"] = f"bytes={have}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                status = getattr(resp, "status", 200)
                mode = "ab" if (have > 0 and status == 206) else "wb"
                if mode == "wb":
                    have = 0
                with part.open(mode) as f:
                    while True:
                        chunk = resp.read(2 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        have += len(chunk)
            if part.stat().st_size != expected_size:
                raise IOError(f"size mismatch: got {part.stat().st_size}, want {expected_size}")
            if expected_sha:
                actual = sha256_file(part)
                if actual != expected_sha:
                    part.unlink()
                    raise IOError(f"sha256 mismatch: got {actual}, want {expected_sha}")
                dest.with_suffix(dest.suffix + ".verified").write_text(f"{expected_size}:{expected_sha}\n")
            part.replace(dest)
            return str(dest), expected_size, "downloaded"
        except Exception as e:
            if attempt == 7:
                raise RuntimeError(f"Failed {url}: {e}") from e
            time.sleep(min(2 ** attempt, 20))
    raise RuntimeError(f"Unreachable {url}")


def main():
    token = load_hf_token()
    manifest_path = ROOT / "upstream_ref/manifests/exlr8-manifest-bit387.json"
    m = json.loads(manifest_path.read_text())
    need_experts = set()
    for layer_str, spec in m["layers"].items():
        layer = int(layer_str)
        widths = set(spec["down"])
        for row in spec["gate"] + spec["up"]:
            widths.update(row)
        sh = spec.get("shared", {})
        if isinstance(sh, dict):
            widths.update(sh["gate"] + sh["up"] + [sh["down"]])
        for w in widths:
            need_experts.add(f"experts/exlr8-layer-{layer:03d}.k{w}.safetensors")
        need_experts.add(f"experts/exlr8-layer-{layer:03d}.index.safetensors")

    exlr8_items = hf_api_tree(EXLR8_REPO, EXLR8_REV, token)
    dflash_items = hf_api_tree(DFLASH_REPO, DFLASH_REV, token)

    tasks = []
    for x in exlr8_items:
        p = x["path"]
        if (
            "/" not in p
            or p.startswith("dense/")
            or p.startswith("index-slices/tp4/")
            or p.startswith("manifests/")
            or p in need_experts
        ):
            sha = (x.get("lfs") or {}).get("oid")
            url = f"https://huggingface.co/{EXLR8_REPO}/resolve/{EXLR8_REV}/{p}"
            tasks.append((url, EXLR8_DIR / p, int(x["size"]), sha))

    for x in dflash_items:
        p = x["path"]
        if p in ("config.json", "model.safetensors", "README.md"):
            sha = (x.get("lfs") or {}).get("oid")
            url = f"https://huggingface.co/{DFLASH_REPO}/resolve/{DFLASH_REV}/{p}"
            tasks.append((url, DFLASH_DIR / p, int(x["size"]), sha))

    # Sort small files first so dense/index/dflash finish immediately!
    tasks.sort(key=lambda t: t[2])
    total_bytes = sum(t[2] for t in tasks)
    print(f"Downloading {len(tasks)} files ({total_bytes / 1e9:.2f} GB) with 6 workers...", flush=True)

    done_bytes = 0
    done_files = 0
    t0 = time.time()
    workers = int(os.environ.get("DL_WORKERS", "6"))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(download_one, u, d, s, sha, token): (d, s) for u, d, s, sha in tasks}
        for fut in as_completed(futs):
            path, sz, status = fut.result()
            done_bytes += sz
            done_files += 1
            elapsed = max(time.time() - t0, 1e-3)
            rate = done_bytes / elapsed / 1e6
            if done_files % 10 == 0 or sz > 500_000_000 or done_files == len(tasks):
                print(
                    f"[{done_files}/{len(tasks)}] {done_bytes/1e9:.2f}/{total_bytes/1e9:.2f} GB "
                    f"({100*done_bytes/total_bytes:.1f}%) avg={rate:.1f} MB/s last={Path(path).name} ({status})",
                    flush=True,
                )
    print("ALL UPSTREAM WEIGHTS DOWNLOADED AND VERIFIED!", flush=True)


if __name__ == "__main__":
    main()
