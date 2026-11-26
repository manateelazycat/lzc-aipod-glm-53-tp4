#!/usr/bin/env python3
"""Incrementally compact upstream bit387 experts into 4 TP=4 rank directories + 64KB headers.
Watches work/upstream_weights/glm-5.3-exlr8-k2-k3-k4 as layers finish downloading and compacts
ranks 0..3 using g6load compact with xxhash64 verification. No quantization or weight modification."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("/home/andy/lzc-aipod-glm-53-tp4")
SRC = ROOT / "work/upstream_weights/glm-5.3-exlr8-k2-k3-k4"
OUT = ROOT / "work/tp4_shards"
G6LOAD = ROOT / "gr8_thor/engine/loader-rs/target/release/g6load"
MANIFEST = ROOT / "upstream_ref/manifests/exlr8-manifest-bit387.json"
WEIGHT_SET_ID = "glm-5.3-exlr8-bit387-v0.7-9e25c28a-tp4"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(16 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def compact_rank_layer(layer: int, rank: int, widths: list[int]) -> list[dict]:
    per_layer_out = OUT / "per-layer-compact" / f"rank{rank}" / f"L{layer:03d}"
    cmd = [
        str(G6LOAD),
        "compact",
        "--slices", str(SRC / "index-slices"),
        "--v2", str(SRC / "experts"),
        "--tp", "4",
        "--rank", str(rank),
        "--manifest", str(MANIFEST),
        "--layers", str(layer),
        "--out", str(per_layer_out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"g6load compact L{layer:03d} r{rank} failed: {res.stderr.strip()}")
    target = OUT / f"rank{rank}-expert-bytes"
    target.mkdir(parents=True, exist_ok=True)
    recs = []
    for p in sorted(per_layer_out.iterdir()):
        dst = target / p.name
        if not dst.exists():
            os.link(p, dst)
        recs.append({"rank": rank, "name": p.name, "size": p.stat().st_size, "sha256": sha256_file(p)})
    return recs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST.read_text())
    receipts = OUT / "receipts"
    receipts.mkdir(parents=True, exist_ok=True)
    header_root = OUT / "expert-headers"
    header_root.mkdir(parents=True, exist_ok=True)

    while True:
        completed = []
        for layer in range(3, 79):
            receipt = receipts / f"L{layer:03d}.json"
            if receipt.exists():
                completed.append(layer)
                continue
            spec = manifest["layers"][str(layer)]
            widths = set(spec["down"])
            for row in spec["gate"] + spec["up"]:
                widths.update(row)
            shared = spec.get("shared", {})
            if isinstance(shared, dict):
                widths.update(shared["gate"] + shared["up"] + [shared["down"]])
            widths_sorted = sorted(widths)
            req = [SRC / "experts" / f"exlr8-layer-{layer:03d}.index.safetensors"]
            req += [SRC / "experts" / f"exlr8-layer-{layer:03d}.k{k}.safetensors" for k in widths_sorted]
            # Wait until file exists AND its .verified marker exists (download_upstream_weights writes .verified after sha256)
            ready = True
            for p in req:
                if not p.is_file() or not p.with_suffix(p.suffix + ".verified").is_file():
                    ready = False
                    break
            if not ready:
                continue

            t0 = time.time()
            with ThreadPoolExecutor(max_workers=4) as ex:
                futs = [ex.submit(compact_rank_layer, layer, r, widths_sorted) for r in range(4)]
                all_recs = []
                for f in futs:
                    all_recs.extend(f.result())

            headers = []
            for k in widths_sorted:
                name = f"exlr8-layer-{layer:03d}.k{k}.safetensors"
                orig = SRC / "experts" / name
                with orig.open("rb") as f:
                    payload = f.read(65536)
                (header_root / name).write_bytes(payload)
                headers.append({
                    "name": name,
                    "header_size": len(payload),
                    "header_sha256": hashlib.sha256(payload).hexdigest(),
                    "original_size": orig.stat().st_size,
                })

            receipt.write_text(json.dumps({
                "layer": layer,
                "widths": widths_sorted,
                "headers": headers,
                "files": all_recs,
            }, indent=2) + "\n")
            completed.append(layer)
            print(f"[compact] L{layer:03d} (k={widths_sorted}) 4 ranks done in {time.time()-t0:.1f}s ({len(completed)}/76)", flush=True)

        if len(completed) == 76:
            # Build consolidated expert-headers.json
            all_headers = []
            for layer in range(3, 79):
                rec = json.loads((receipts / f"L{layer:03d}.json").read_text())
                all_headers.extend(rec["headers"])
            (OUT / "expert-headers.json").write_text(json.dumps({
                "weight_set_id": WEIGHT_SET_ID,
                "source_repository": "kindlingai/glm-5.3-exlr8-k2-k3-k4",
                "source_revision": "9e25c28a2e8808d8b2599d780521fd6af24e7558",
                "files": all_headers,
            }, indent=2) + "\n")
            print(f"[compact] ALL 76/76 layers compacted and verified! Wrote {OUT / 'expert-headers.json'}", flush=True)
            break
        if not args.watch:
            print(f"[compact] Progress: {len(completed)}/76 layers ready", flush=True)
            break
        time.sleep(15)


if __name__ == "__main__":
    main()
