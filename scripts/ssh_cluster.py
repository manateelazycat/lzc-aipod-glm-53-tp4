#!/usr/bin/env python3
"""Cluster SSH & cleanup utility for the 4 Jetson AGX Thor T5000 nodes."""
import os
import pty
import select
import sys
import time
from concurrent.futures import ThreadPoolExecutor

NODES = [
    ("rank0", "192.168.1.124", "1421826028433"),
    ("rank1", "192.168.1.104", "1421826028434"),
    ("rank2", "192.168.1.160", "1421826028250"),
    ("rank3", "192.168.1.134", "1421826028139"),
]


def ssh_exec(ip: str, cmd: str, password: str = "nvidia", timeout: int = 120) -> tuple[int, str]:
    pid, fd = pty.fork()
    if pid == 0:
        os.execvp(
            "ssh",
            [
                "ssh",
                "-o", "StrictHostKeyChecking=no",
                "-o", "UserKnownHostsFile=/dev/null",
                "-o", "ConnectTimeout=10",
                f"nvidia@{ip}",
                cmd,
            ],
        )
    out = b""
    deadline = time.time() + timeout
    last_pw_len = -1
    while time.time() < deadline:
        r, _, _ = select.select([fd], [], [], 0.5)
        if r:
            try:
                chunk = os.read(fd, 8192)
                if not chunk:
                    break
                out += chunk
                tail = out[-160:].lower()
                if (b"password:" in tail or b"password for" in tail) and len(out) != last_pw_len:
                    os.write(fd, (password + "\n").encode())
                    last_pw_len = len(out)
            except OSError:
                break
        else:
            wpid, status = os.waitpid(pid, os.WNOHANG)
            if wpid == pid:
                try:
                    os.close(fd)
                except OSError:
                    pass
                rc = os.waitstatus_to_exitcode(status)
                return rc, out.decode("utf-8", errors="replace")
    try:
        os.close(fd)
    except OSError:
        pass
    try:
        _, status = os.waitpid(pid, 0)
        rc = os.waitstatus_to_exitcode(status)
    except ChildProcessError:
        rc = -1
    return rc, out.decode("utf-8", errors="replace")


def run_all(cmd: str, timeout: int = 180):
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [(name, ip, ex.submit(ssh_exec, ip, cmd, "nvidia", timeout)) for name, ip, _ in NODES]
        for name, ip, f in futs:
            rc, out = f.result()
            print(f"=== {name} ({ip}) rc={rc} ===")
            print(out.strip())


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: ssh_cluster.py <cmd> | --node <ip> <cmd>")
        sys.exit(2)
    if sys.argv[1] == "--node":
        rc, out = ssh_exec(sys.argv[2], sys.argv[3], timeout=600)
        print(out)
        sys.exit(rc)
    run_all(sys.argv[1])
