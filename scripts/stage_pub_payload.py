#!/usr/bin/env python3
"""Prepare hardlinked flat publication payload for dual-source HF + ModelScope upload.
Layout under publication/payload/model/:
  common/   : config.json, generation_config.json, tokenizer*.json, chat_template.jinja,
              exlr8-manifest-bit387.json, exlr8-dense-000..078.safetensors, exlr8-vocab.safetensors,
              index-slices-tp4.tar, expert-headers.json, expert-headers-tp4.tar
  dflash2/  : unmodified upstream GLM-5.3-DFlash2 (config.json, model.safetensors, README.md)
  rank0..3/ : per-rank compacted exlr8-layer-*.safetensors + .g6map files
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("/home/andy/lzc-aipod-glm-53-tp4")
UP_BASE = ROOT / "work/upstream_weights/glm-5.3-exlr8-k2-k3-k4"
UP_DFL = ROOT / "work/upstream_weights/GLM-5.3-DFlash2"
SHARDS = ROOT / "work/tp4_shards"
PAYLOAD = ROOT / "publication/payload/model"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while blk := f.read(16 << 20):
            h.update(blk)
    return h.hexdigest()


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if dst.stat().st_size == src.stat().st_size:
            return
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def make_deterministic_tar(dst_tar: Path, entries: list[tuple[str, Path]]) -> None:
    with tarfile.open(dst_tar, "w") as tf:
        for arcname, p in entries:
            ti = tf.gettarinfo(str(p), arcname=arcname)
            ti.uid = ti.gid = 0
            ti.uname = ti.gname = "root"
            ti.mtime = 1700000000
            with p.open("rb") as f:
                tf.addfile(ti, f)


def main() -> None:
    for role in ("common", "dflash2", "rank0", "rank1", "rank2", "rank3"):
        (PAYLOAD / role).mkdir(parents=True, exist_ok=True)

    # 1. common/ root & manifest files
    common_map = {
        "config.json": UP_BASE / "config.json",
        "generation_config.json": UP_BASE / "generation_config.json",
        "tokenizer.json": UP_BASE / "tokenizer.json",
        "tokenizer_config.json": UP_BASE / "tokenizer_config.json",
        "chat_template.jinja": UP_BASE / "chat_template.jinja",
        "exlr8-manifest-bit387.json": UP_BASE / "manifests/exlr8-manifest-bit387.json",
        "expert-headers.json": SHARDS / "expert-headers.json",
    }
    for name, src in common_map.items():
        assert src.is_file(), f"Missing common file: {src}"
        link_or_copy(src, PAYLOAD / "common" / name)

    # 1b. dense/*.safetensors (80 files: exlr8-dense-000..078 + exlr8-vocab)
    dense_files = sorted(p for p in (UP_BASE / "dense").glob("*.safetensors") if p.is_file())
    assert len(dense_files) == 80, f"Expected 80 dense safetensors, got {len(dense_files)}"
    for p in dense_files:
        link_or_copy(p, PAYLOAD / "common" / p.name)

    # 1c. Deterministic expert-headers-tp4.tar (~5.4 MB)
    headers_entries = [(p.name, p) for p in sorted((SHARDS / "expert-headers").glob("*.safetensors"))]
    assert len(headers_entries) == 86, f"Expected 86 expert headers, got {len(headers_entries)}"
    make_deterministic_tar(PAYLOAD / "common/expert-headers-tp4.tar", headers_entries)

    # 1d. Deterministic index-slices-tp4.tar (preserves tp4/k{2,3,4}/* layout)
    slice_root = UP_BASE / "index-slices"
    slice_entries = [
        (str(p.relative_to(slice_root)), p)
        for p in sorted(slice_root.rglob("*.safetensors"))
        if p.is_file()
    ]
    assert len(slice_entries) > 0, "No index-slices safetensors found"
    make_deterministic_tar(PAYLOAD / "common/index-slices-tp4.tar", slice_entries)

    # 2. dflash2/ (unmodified upstream)
    for name in ("config.json", "model.safetensors", "README.md"):
        src = UP_DFL / name
        assert src.is_file(), f"Missing DFlash2 file: {src}"
        link_or_copy(src, PAYLOAD / "dflash2" / name)

    # 3. rank0..3/ (pre-computed sha256s from compaction receipts)
    known_sha: dict[str, str] = {}
    for rp in sorted((SHARDS / "receipts").glob("L*.json")):
        rec = json.loads(rp.read_text())
        for item in rec.get("files", []):
            known_sha[f"rank{item['rank']}/{item['name']}"] = item["sha256"]

    for r in range(4):
        src_dir = SHARDS / f"rank{r}-expert-bytes"
        dst_dir = PAYLOAD / f"rank{r}"
        for p in sorted(src_dir.iterdir()):
            if p.is_file():
                link_or_copy(p, dst_dir / p.name)

    all_files = []
    for role in ("common", "dflash2", "rank0", "rank1", "rank2", "rank3"):
        for p in sorted((PAYLOAD / role).iterdir()):
            if p.is_file():
                all_files.append((f"{role}/{p.name}", p))

    to_hash = [(rel, p) for rel, p in all_files if rel not in known_sha]
    print(f"[stage-pub] Total files: {len(all_files)}, hashing {len(to_hash)} non-receipt files...", flush=True)

    def hash_one(item):
        rel, p = item
        return rel, sha256_file(p)

    with ThreadPoolExecutor(max_workers=8) as ex:
        for rel, digest in ex.map(hash_one, to_hash):
            known_sha[rel] = digest

    rows = []
    total_bytes = 0
    for rel, p in all_files:
        sz = p.stat().st_size
        total_bytes += sz
        rows.append({"path": rel, "size": sz, "sha256": known_sha[rel]})

    out_path = ROOT / "publication/model-inputs.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"files": rows, "totalBytes": total_bytes}, indent=2) + "\n")
    print(f"[stage-pub] Prepared {len(rows)} files ({total_bytes / (1<<30):.2f} GiB) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
