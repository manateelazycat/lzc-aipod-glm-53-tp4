"""Parallelize Hugging Face LFS multipart PUTs over physical NIC with DoH fallback."""
from concurrent.futures import ThreadPoolExecutor


def install_parallel_multipart(workers: int = 16, physical_payload: bool = True, interface: str = "enp2s0") -> None:
    import huggingface_hub.lfs as lfs
    from huggingface_hub import constants

    assert 1 <= workers <= 64
    constants.HF_HUB_DISABLE_XET = True

    if physical_payload:
        import ipaddress
        import socket
        import threading
        import time
        import requests
        import urllib3
        from requests.adapters import HTTPAdapter

        s3_host = "hf-hub-lfs-us-east-1.s3-accelerate.amazonaws.com"
        answer = requests.get("https://dns.google/resolve", params={"name": s3_host, "type": "A"}, timeout=30).json()
        addresses = [
            row["data"]
            for row in answer.get("Answer", [])
            if row.get("type") == 1 and ipaddress.ip_address(row["data"]).is_global
        ]
        assert addresses and answer.get("Status") == 0, f"DoH lookup failed for {s3_host}"
        original_getaddrinfo = socket.getaddrinfo
        doh_cache = {s3_host: addresses}
        cache_lock = threading.Lock()

        def resolve(name, *args, **kwargs):
            key = name.decode() if isinstance(name, bytes) else name
            with cache_lock:
                ips = doh_cache.get(key)
            if ips:
                chosen = ips[threading.get_native_id() % len(ips)]
                return original_getaddrinfo(chosen, *args, **kwargs)
            try:
                return original_getaddrinfo(name, *args, **kwargs)
            except socket.gaierror:
                if isinstance(key, str) and (key.endswith(".hf.co") or key == "huggingface.co" or key.endswith(".amazonaws.com")):
                    ans = requests.get("https://dns.google/resolve", params={"name": key, "type": "A"}, timeout=15).json()
                    found = [
                        r["data"]
                        for r in ans.get("Answer", [])
                        if r.get("type") == 1 and ipaddress.ip_address(r["data"]).is_global
                    ]
                    if found:
                        with cache_lock:
                            doh_cache[key] = found
                        return original_getaddrinfo(found[0], *args, **kwargs)
                raise

        socket.getaddrinfo = resolve

        class PhysicalPayloadAdapter(HTTPAdapter):
            def init_poolmanager(self, *args, **kwargs):
                kwargs["socket_options"] = urllib3.connection.HTTPConnection.default_socket_options + [
                    (socket.SOL_SOCKET, socket.SO_BINDTODEVICE, interface.encode() + b"\0")
                ]
                super().init_poolmanager(*args, **kwargs)

        local = threading.local()

        def get_client():
            if not hasattr(local, "client"):
                sess = requests.Session()
                sess.trust_env = False
                sess.mount("https://", PhysicalPayloadAdapter(pool_connections=64, pool_maxsize=64))
                local.client = sess
            return local.client

    def upload_parts(operation, sorted_parts_urls, chunk_size):
        def upload_one(item):
            index, url = item
            with operation.as_file(with_tqdm=False) as source:
                with lfs.SliceFileObj(source, seek_from=index * chunk_size, read_limit=chunk_size) as data:
                    if physical_payload:
                        for attempt in range(5):
                            try:
                                data.seek(0)
                                resp = get_client().put(url, data=data, timeout=(20, 240))
                                resp.raise_for_status()
                                break
                            except Exception:
                                if attempt == 4:
                                    raise
                                time.sleep(0.5 * (2 ** attempt))
                    else:
                        resp = lfs.http_backoff("PUT", url, data=data)
                        lfs.hf_raise_for_status(resp)
                    assert resp.headers.get("etag"), "Multipart part missing ETag"
                    return resp.headers

        with ThreadPoolExecutor(max_workers=min(workers, len(sorted_parts_urls))) as pool:
            return list(pool.map(upload_one, enumerate(sorted_parts_urls)))

    lfs._upload_parts_iteratively = upload_parts
