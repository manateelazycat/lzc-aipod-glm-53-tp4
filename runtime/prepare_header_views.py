#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Create sparse, explicitly marked header views; expert bytes must come from checked compact maps."""
import argparse
import hashlib
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--headers", required=True, type=Path)
    parser.add_argument("--compact", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    for entry in manifest["files"]:
        name = entry["name"]
        if Path(name).name != name:
            raise ValueError("invalid header file name")
        payload = (args.headers / name).read_bytes()
        if len(payload) != entry["header_size"] or hashlib.sha256(payload).hexdigest() != entry["header_sha256"]:
            raise ValueError(f"header checksum mismatch: {name}")
        mapping = (args.compact / (name + ".g6map")).read_text()
        if mapping.splitlines()[0] != f'g6map-v1 {entry["original_size"]}':
            raise ValueError(f"map original size mismatch: {name}")
        target = args.out / name
        valid = False
        if target.exists() and target.stat().st_size == entry["original_size"]:
            with target.open("rb") as source:
                valid = source.read(len(payload)) == payload
        if not valid:
            temporary = target.with_name(target.name + ".tmp")
            with temporary.open("wb") as destination:
                destination.write(payload)
                destination.truncate(entry["original_size"])
                destination.flush()
                os.fsync(destination.fileno())
            os.replace(temporary, target)
        (args.out / (name + ".header-only")).write_text(json.dumps(entry, sort_keys=True) + "\n")
    print(json.dumps({"header_views": len(manifest["files"]), "weight_set_id": manifest["weight_set_id"]}))


if __name__ == "__main__":
    main()
