#!/usr/bin/env python3
"""Incrementally stage compacted TP4 rank shards + expert headers to the 4 Thor nodes as layers finish."""
import argparse
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("/home/andy/lzc-aipod-glm-53-tp4")
SHARDS = ROOT / "work/tp4_shards"
DFLASH_SRC = ROOT / "work/upstream_weights/GLM-5.3-DFlash2"
DATA_DIR = "/var/lib/lzc-ai-agent/data/cloud.lazycat.aipod.glm-53-exlr8-k4-tp4/model"
NODES = [
    (0, "192.168.1.124"),
    (1, "192.168.1.104"),
    (2, "192.168.1.160"),
    (3, "192.168.1.134"),
]


def sync_node(rank: int, ip: str, sync_dflash: bool):
    rdir = SHARDS / f"rank{rank}-expert-bytes"
    if rdir.is_dir():
        subprocess.run(
            ["rsync", "-az", f"{rdir}/", f"nvidia@{ip}:{DATA_DIR}/compact/"],
            check=True,
        )
    hdir = SHARDS / "expert-headers"
    if hdir.is_dir():
        subprocess.run(
            ["rsync", "-az", f"{hdir}/", f"nvidia@{ip}:{DATA_DIR}/expert-headers/"],
            check=True,
        )
    hjson = SHARDS / "expert-headers.json"
    if hjson.is_file():
        subprocess.run(
            ["rsync", "-az", str(hjson), f"nvidia@{ip}:{DATA_DIR}/expert-headers.json"],
            check=True,
        )
    if sync_dflash and (DFLASH_SRC / "model.safetensors.verified").is_file():
        subprocess.run(
            [
                "rsync", "-az", "--exclude", "*.verified", "--exclude", "*.part",
                f"{DFLASH_SRC}/", f"nvidia@{ip}:{DATA_DIR}/dflash2/",
            ],
            check=True,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    last_count = -1
    dflash_done = False

    while True:
        receipts = list((SHARDS / "receipts").glob("L*.json")) if (SHARDS / "receipts").is_dir() else []
        n = len(receipts)
        dflash_ready = (DFLASH_SRC / "model.safetensors.verified").is_file()
        all_done = (SHARDS / "expert-headers.json").is_file() and n == 76

        if n > last_count or (dflash_ready and not dflash_done) or all_done:
            t0 = time.time()
            with ThreadPoolExecutor(max_workers=4) as ex:
                futs = [ex.submit(sync_node, r, ip, dflash_ready and not dflash_done) for r, ip in NODES]
                for f in futs:
                    f.result()
            if dflash_ready:
                dflash_done = True
            last_count = n
            print(f"[stage] Synced {n}/76 compacted layers (dflash={dflash_done}) to 4 Thor nodes in {time.time()-t0:.1f}s", flush=True)

        if all_done and dflash_done:
            print("[stage] ALL 76/76 layers + expert-headers.json + DFlash2 staged on all 4 Thor nodes!", flush=True)
            break
        if not args.watch:
            break
        time.sleep(20)


if __name__ == "__main__":
    main()
