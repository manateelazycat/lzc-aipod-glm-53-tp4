#!/usr/bin/env python3
"""Healthcheck for Rank 0: verifies g6front-rs /health and /v1/models."""
import json
import os
import urllib.request

port = os.environ.get("PORT", "18964")
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with opener.open(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
    assert resp.status == 200, f"unexpected /health status: {resp.status}"
with opener.open(f"http://127.0.0.1:{port}/v1/models", timeout=5) as resp:
    assert resp.status == 200, f"unexpected /v1/models status: {resp.status}"
    payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    assert payload.get("data"), f"empty /v1/models payload: {payload!r}"
