"""Short-lived, authenticated 4-node switched optical-network & TMR auto-repair helper.

Python stdlib only. Runs in the GLM-5.3 EXLR8 K4 TP4 runtime image using runc, host
networking, NET_ADMIN, NET_RAW, DAC_OVERRIDE, and SYS_MODULE (for reloading
lzc_mgbe_zc.ko after optical link/FEC healing resets nvethernet FRP filters).
Inference containers never receive NET_ADMIN, DAC_OVERRIDE, or SYS_MODULE.
"""
import base64
import ctypes
import errno
import fcntl
import hashlib
import hmac
import ipaddress
import json
import os
import platform
from pathlib import Path
import re
import select
import signal
import socket
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

IFACE = re.compile(r"^mgbe[0-3]_0$")
ETHERTYPE = 0x88B7
TARGET_MTU = 8966
MACSEC_OVERHEAD = 34
DISCOVERY_INTERVAL = 0.4
DISCOVERY_PEER_TIMEOUT = 3.0
AUTO_ROUTE_METRICS = (19370, 19371, 19372)
OWNED_ROUTE_METRIC = 19372

# UAPI constants from mgbe_zc_uapi.h:
# struct mgbe_zc_port_info = 68 bytes -> _IOWR('Z', 1, 68) = 0xC0445A01
# MGBE_ZC_IOC_PORT_REINIT  = _IOWR('Z', 7, 4)  = 0xC0045A07
MGBE_ZC_IOC_PORT_INFO = 0xC0445A01
MGBE_ZC_IOC_PORT_REINIT = 0xC0045A07
PORT_INFO_FMT = "<II16s6s2xIII2I2III"


def attributes(data):
    result = {}
    while len(data) >= 4:
        length, kind = struct.unpack_from("HH", data)
        if length < 4 or length > len(data):
            break
        result[kind & 0x3FFF] = data[4:length]
        data = data[(length + 3) & ~3:]
    return result


def attribute(kind, data):
    raw = struct.pack("HH", len(data) + 4, kind) + data
    return raw + bytes((-len(raw)) % 4)


class Kernel:
    def request(self, kind, body, flags=0x301):
        with socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, socket.NETLINK_ROUTE) as sock:
            sock.settimeout(3)
            sock.bind((0, 0))
            sock.send(struct.pack("IHHII", 16 + len(body), kind, flags, 1, 0) + body)
            result = []
            while True:
                packet = sock.recv(65536)
                while len(packet) >= 16:
                    size, msg, _, _, _ = struct.unpack_from("IHHII", packet)
                    if size < 16 or size > len(packet):
                        raise RuntimeError("Invalid netlink response")
                    data = packet[16:size]
                    if msg == 3:
                        return result
                    if msg == 2:
                        code = struct.unpack_from("i", data)[0]
                        if code:
                            raise OSError(-code, os.strerror(-code))
                        return result
                    result.append(data)
                    packet = packet[(size + 3) & ~3:]

    def snapshot(self):
        links = {}
        for data in self.request(18, struct.pack("BxHiII", 0, 0, 0, 0, 0)):
            _, _, index, flags, _ = struct.unpack_from("BxHiII", data)
            attrs = attributes(data[16:])
            name = attrs.get(3, b"").rstrip(b"\0").decode()
            links[index] = {
                "name": name,
                "index": index,
                "mac": attrs.get(1, b"").hex(":"),
                "mtu": struct.unpack("I", attrs.get(4, bytes(4)))[0],
                "up": bool(flags & 1),
                "carrier": bool(flags & 0x10000),
                "addresses": [],
            }
        for data in self.request(22, struct.pack("BBBBI", socket.AF_INET, 0, 0, 0, 0)):
            family, prefix, _, _, index = struct.unpack_from("BBBBI", data)
            attrs = attributes(data[8:])
            raw = attrs.get(2, attrs.get(1))
            if family == socket.AF_INET and raw and index in links:
                links[index]["addresses"].append(socket.inet_ntoa(raw) + "/" + str(prefix))
        routes = []
        for data in self.request(26, bytes([socket.AF_INET]) + bytes(11)):
            family, prefix, _, _, _, _, _, _, _ = struct.unpack_from("BBBBBBBBI", data)
            attrs = attributes(data[12:])
            if family != socket.AF_INET or 4 not in attrs:
                continue
            index = struct.unpack("I", attrs[4])[0]
            metrics = attributes(attrs.get(8, b""))
            routes.append({
                "network": socket.inet_ntoa(attrs.get(1, bytes(4))) + "/" + str(prefix),
                "interface": links.get(index, {}).get("name", ""),
                "metric": struct.unpack("I", attrs.get(6, bytes(4)))[0],
                "mtu": struct.unpack("I", metrics.get(2, bytes(4)))[0],
            })
        return {"interfaces": list(links.values()), "routes": routes}

    def up(self, interface, enabled):
        index = socket.if_nametoindex(interface)
        self.request(16, struct.pack("BxHiII", 0, 0, index, int(enabled), 1), 5)

    def mtu(self, interface, value):
        index = socket.if_nametoindex(interface)
        body = struct.pack("BxHiII", 0, 0, index, 0, 0)
        self.request(16, body + attribute(4, struct.pack("I", value)), 5)

    def address(self, interface, cidr, add):
        addr = ipaddress.IPv4Interface(cidr)
        body = struct.pack("BBBBI", socket.AF_INET, addr.network.prefixlen, 0, 0,
                           socket.if_nametoindex(interface))
        body += attribute(1, addr.ip.packed) + attribute(2, addr.ip.packed)
        body += attribute(4, addr.network.broadcast_address.packed)
        self.request(20 if add else 21, body, 0x605 if add else 5)

    def check_address_free(self, interface, cidr):
        target = ipaddress.IPv4Interface(cidr).ip.packed
        with socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.htons(0x0806)) as sock:
            sock.bind((interface, 0))
            mac = next(i["mac"] for i in self.snapshot()["interfaces"] if i["name"] == interface)
            source = bytes.fromhex(mac.replace(":", ""))
            arp = struct.pack("!HHBBH6s4s6s4s", 1, 0x0800, 6, 4, 1, source, bytes(4), bytes(6), target)
            frame = bytes([255]) * 6 + source + b"\x08\x06" + arp
            for _ in range(2):
                sock.send(frame)
                deadline = time.monotonic() + 0.25
                while time.monotonic() < deadline:
                    if not select.select([sock], [], [], max(0, deadline - time.monotonic()))[0]:
                        break
                    response, address = sock.recvfrom(2048)
                    if address[2] == socket.PACKET_OUTGOING or len(response) < 42:
                        continue
                    if response[28:32] == target and response[22:28] != source:
                        raise ValueError("光口 IPv4 已被其他设备占用: " + str(ipaddress.IPv4Address(target)))

    def route(self, interface, peer, mtu, add, replace=False, metric=OWNED_ROUTE_METRIC):
        if add:
            body = struct.pack("BBBBBBBBI", socket.AF_INET, 32, 0, 0, 254, 4, 253, 1, 0)
        else:
            # RTPROT_UNSPEC (0), RT_SCOPE_NOWHERE (255), RTN_UNSPEC (0) so RTM_DELROUTE
            # matches stale /32 host routes regardless of rtm_protocol (e.g. proto boot=3 vs static=4).
            body = struct.pack("BBBBBBBBI", socket.AF_INET, 32, 0, 0, 254, 0, 255, 0, 0)
        body += attribute(1, ipaddress.IPv4Address(peer).packed)
        body += attribute(4, struct.pack("I", socket.if_nametoindex(interface)))
        if add or metric > 0:
            body += attribute(6, struct.pack("I", metric))
        if add and mtu > 0:
            body += attribute(8, attribute(2, struct.pack("I", mtu)))
        self.request(24 if add else 25, body, (0x505 if replace else 0x605) if add else 5)

    def neighbor(self, interface, peer, mac):
        body = struct.pack("BxxxiHBB", socket.AF_INET, socket.if_nametoindex(interface), 0x80, 0, 1)
        body += attribute(1, ipaddress.IPv4Address(peer).packed)
        body += attribute(2, bytes.fromhex(mac.replace(":", "")))
        self.request(28, body, 0x505)


def linux_module_syscalls():
    machine = platform.machine()
    if machine == "aarch64":
        return 106, 273  # __NR_delete_module, __NR_finit_module
    if machine == "x86_64":
        return 176, 313
    raise RuntimeError("Unsupported architecture for kernel module reload: " + machine)


def query_tmr_ports(dev_path="/dev/mgbe_zc", initstate_path="/sys/module/lzc_mgbe_zc/initstate"):
    try:
        if Path(initstate_path).read_text().strip() != "live":
            return None
        fd = os.open(dev_path, os.O_RDWR | os.O_CLOEXEC)
    except OSError:
        return None
    try:
        ports = {}
        for p in range(4):
            buf = bytearray(struct.calcsize(PORT_INFO_FMT))
            struct.pack_into("<I", buf, 0, p)
            fcntl.ioctl(fd, MGBE_ZC_IOC_PORT_INFO, buf, True)
            unpacked = struct.unpack(PORT_INFO_FMT, bytes(buf))
            ifname = unpacked[2].split(b"\0", 1)[0].decode("ascii", errors="replace")
            ports[ifname or f"mgbe{p}_0"] = {
                "port": unpacked[0],
                "present": bool(unpacked[1]),
                "mac": unpacked[3].hex(":"),
                "linkUp": bool(unpacked[4]),
                "mtu": unpacked[5],
            }
        return ports
    except OSError:
        return None
    finally:
        os.close(fd)


def tmr_ports_match_links(links, dev_path="/dev/mgbe_zc", initstate_path="/sys/module/lzc_mgbe_zc/initstate"):
    ports = query_tmr_ports(dev_path=dev_path, initstate_path=initstate_path)
    if not ports or len(ports) != 4:
        return False
    for idx in range(4):
        name = f"mgbe{idx}_0"
        link = links.get(name)
        info = ports.get(name)
        if not link or not info:
            return False
        if not info["present"] or not link["up"] or not link["carrier"]:
            return False
        if info["mac"].lower() != link["mac"].lower():
            return False
    return True


def reload_tmr_module(modules_dir="/host-modules", dev_path="/dev/mgbe_zc", initstate_path="/sys/module/lzc_mgbe_zc/initstate"):
    # First attempt non-disruptive ioctl PORT_REINIT if supported by driver.
    if Path(dev_path).exists():
        try:
            fd = os.open(dev_path, os.O_RDWR | os.O_CLOEXEC)
            try:
                reinit_ok = True
                for p in range(4):
                    buf = bytearray(struct.pack("<I", p))
                    fcntl.ioctl(fd, MGBE_ZC_IOC_PORT_REINIT, buf, True)
                if reinit_ok:
                    return
            except OSError:
                pass
            finally:
                os.close(fd)
        except OSError:
            pass

    ko_candidates = []
    rel = os.uname().release
    base = Path(modules_dir) / rel
    if (base / "extra" / "lzc_mgbe_zc.ko").is_file():
        ko_candidates.append(base / "extra" / "lzc_mgbe_zc.ko")
    elif base.is_dir():
        ko_candidates.extend(sorted(base.rglob("lzc_mgbe_zc.ko")))
    if not ko_candidates:
        raise RuntimeError(f"未找到 TMR 驱动模块 lzc_mgbe_zc.ko ({base})")

    nr_delete, nr_finit = linux_module_syscalls()
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long

    if Path(initstate_path).exists():
        rc = libc.syscall(ctypes.c_long(nr_delete), ctypes.c_char_p(b"lzc_mgbe_zc"), ctypes.c_int(0))
        if rc != 0:
            err = ctypes.get_errno()
            if err != errno.ENOENT:
                raise OSError(err, f"卸载旧 lzc_mgbe_zc 模块失败: {os.strerror(err)}")
        time.sleep(0.05)

    ko_fd = os.open(str(ko_candidates[0]), os.O_RDONLY | os.O_CLOEXEC)
    try:
        for attempt in range(2):
            rc = libc.syscall(ctypes.c_long(nr_finit), ctypes.c_int(ko_fd), ctypes.c_char_p(b""), ctypes.c_int(0))
            if rc == 0:
                break
            err = ctypes.get_errno()
            if err == errno.EEXIST:
                break
            if err == errno.ENOMEM and attempt == 0:
                try:
                    os.sync()
                    for vm_knob, val in (("/proc/sys/vm/drop_caches", "3\n"), ("/proc/sys/vm/compact_memory", "1\n")):
                        if Path(vm_knob).exists():
                            Path(vm_knob).write_text(val)
                    time.sleep(0.2)
                except OSError:
                    pass
                continue
            raise OSError(err, f"重新加载 lzc_mgbe_zc.ko 失败: {os.strerror(err)}")
    finally:
        os.close(ko_fd)


def arp_neighbor_macs(interface):
    macs = []
    try:
        for line in Path("/proc/net/arp").read_text().splitlines()[1:]:
            cols = line.split()
            if len(cols) >= 6 and cols[5] == interface and cols[2] != "0x0":
                raw = cols[3].replace(":", "")
                if len(raw) == 12 and raw != "000000000000":
                    val = bytes.fromhex(raw)
                    if val not in macs:
                        macs.append(val)
    except (OSError, ValueError):
        pass
    return macs


def atomic_write(path, data, mode=0o600):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    with os.fdopen(fd, "wb") as stream:
        os.fchmod(stream.fileno(), mode)
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def usable(cidr):
    addr = ipaddress.IPv4Interface(cidr)
    return (
        not addr.ip.is_loopback
        and not addr.ip.is_multicast
        and not addr.ip.is_unspecified
        and addr.ip not in (addr.network.network_address, addr.network.broadcast_address)
    )


class Transaction:
    def __init__(self, config, kernel=None, tmr_checker=None, tmr_reloader=None):
        self.config = config
        self.kernel = kernel or Kernel()
        self.tmr_checker = tmr_checker or self._default_tmr_checker
        self.tmr_reloader = tmr_reloader or self._default_tmr_reloader
        self.secret = config["secret"].encode()
        self.rank = int(config["rank"])
        self.cluster_serials = list(config["clusterSerials"])
        if len(self.cluster_serials) != 4 or not (0 <= self.rank < 4) or self.cluster_serials[self.rank] != config["serial"]:
            raise ValueError("Invalid 4-node cluster topology identity")
        self.lock = threading.RLock()
        self.peers = {}
        self.hint_macs = []
        self.discovery_errors = {}
        self.plan = []
        self.verified = []
        self.changes = []
        self.finished = False
        self.persisted = False
        self.stop = threading.Event()
        self.state = Path(config.get("stateDir", "/state"))
        self.netplan = Path(config.get("netplanDir", "/netplan"))
        self.state.mkdir(parents=True, exist_ok=True)
        self.journal = self.state / ("pending-" + config["job"] + ".json")
        self.saved_files = {}
        self.file_hashes = {}

        lock_dir = Path(config.get("sharedLockDir", str(self.state)))
        lock_dir.mkdir(parents=True, exist_ok=True)
        self.state_lock = (lock_dir / "lock").open("a")
        self.compatibility_locks = []
        try:
            fcntl.flock(self.state_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            directories = {str(self.state), *config.get("compatLockDirs", [])}
            directories.discard(str(lock_dir))
            for directory in sorted(directories):
                folder = Path(directory)
                folder.mkdir(parents=True, exist_ok=True)
                stream = (folder / "lock").open("a")
                self.compatibility_locks.append(stream)
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except Exception:
            for stream in self.compatibility_locks:
                stream.close()
            self.state_lock.close()
            raise

        for path in self.state.glob("pending-*.json"):
            previous = json.loads(path.read_text())
            if not previous.get("finished"):
                self.undo(previous.get("changes", []))
                self.restore_files(previous.get("savedFiles", {}), previous.get("fileHashes", {}))
            path.unlink()
        self.write_journal()

    def _default_tmr_checker(self, links):
        return tmr_ports_match_links(
            links,
            dev_path=self.config.get("tmrDevPath", "/dev/mgbe_zc"),
            initstate_path=self.config.get("tmrInitstatePath", "/sys/module/lzc_mgbe_zc/initstate"),
        )

    def _default_tmr_reloader(self):
        reload_tmr_module(
            modules_dir=self.config.get("modulesDir", "/host-modules"),
            dev_path=self.config.get("tmrDevPath", "/dev/mgbe_zc"),
            initstate_path=self.config.get("tmrInitstatePath", "/sys/module/lzc_mgbe_zc/initstate"),
        )

    def write_journal(self):
        atomic_write(
            self.journal,
            json.dumps({
                "changes": self.changes,
                "finished": self.finished,
                "savedFiles": self.saved_files,
                "fileHashes": self.file_hashes,
            }).encode(),
        )

    def signed(self, value):
        body = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
        return hmac.digest(self.secret, body, "sha256") + body

    def decode(self, data):
        if len(data) < 33 or not hmac.compare_digest(data[:32], hmac.digest(self.secret, data[32:], "sha256")):
            raise ValueError("Invalid peer signature")
        value = json.loads(data[32:])
        if value.get("job") != self.config["job"]:
            raise ValueError("Unexpected optical job")
        peer_serial = value.get("serial")
        if peer_serial not in self.cluster_serials or peer_serial == self.config["serial"]:
            raise ValueError("Unexpected optical peer serial")
        if "rank" in value:
            peer_rank = int(value["rank"])
            if not (0 <= peer_rank < 4) or self.cluster_serials[peer_rank] != peer_serial:
                raise ValueError("Mismatched optical peer rank")
        else:
            value["rank"] = self.cluster_serials.index(peer_serial)
        return value

    def snapshot(self):
        with self.lock:
            snap = self.kernel.snapshot()
            links = self.allowed_from_snapshot(snap)
            version_file = Path(self.config.get("driverVersionFile", "/proc/driver/nvidia/version"))
            driver = version_file.read_bytes() if version_file.is_file() else b""
            if self.config.get("driverSignatureRequired") and not driver:
                raise RuntimeError("NVIDIA driver identity is unavailable")
            hardware = b""
            if self.config.get("hardwareSignatureRequired"):
                model = Path(self.config.get("hardwareModelFile", "/proc/device-tree/model")).read_bytes()
                memory = Path(self.config.get("hardwareMemoryFile", "/proc/meminfo")).read_text()
                total = next(int(line.split()[1]) for line in memory.splitlines() if line.startswith("MemTotal:"))
                architecture = self.config.get("hardwareArchitecture", platform.machine())
                if b"Thor" not in model or architecture != "aarch64" or total < 110 * 1024 * 1024:
                    raise RuntimeError("Unsupported Thor hardware identity")
                hardware = model + b"\n" + architecture.encode() + b"\n" + str(total).encode()
            snap.update({
                "serial": self.config["serial"],
                "rank": self.rank,
                "peers": self.fresh_peers(snap),
                "driverSignature": hashlib.sha256(driver).hexdigest() if driver else "",
                "hardwareSignature": hashlib.sha256(hardware).hexdigest() if hardware else "",
                "discoveryErrors": dict(self.discovery_errors),
                "plan": self.plan,
                "verified": self.verified,
                "finished": self.finished,
                "tmrReady": bool(len(links) == 4 and self.tmr_checker(links)),
            })
            return snap

    def fresh_peers(self, snapshot):
        links = {link["name"]: link for link in snapshot["interfaces"]}
        now = time.monotonic()
        fresh = []
        for _, peer in sorted(self.peers.items()):
            link = links.get(peer["interface"])
            if (
                link is None
                or not link["up"]
                or not link["carrier"]
                or peer["localMac"] != link["mac"]
                or now - peer["seenAt"] > DISCOVERY_PEER_TIMEOUT
            ):
                continue
            fresh.append({k: v for k, v in peer.items() if k not in ("localMac", "seenAt")})
        return fresh

    def allowed_from_snapshot(self, snap):
        excluded = {r["interface"] for r in snap["routes"] if r["network"] == "0.0.0.0/0"}
        for link in snap["interfaces"]:
            if any(str(ipaddress.IPv4Interface(a).ip) == self.config["managementIP"] for a in link["addresses"]):
                excluded.add(link["name"])
        return {
            link["name"]: link
            for link in snap["interfaces"]
            if IFACE.fullmatch(link["name"]) and link["name"] not in excluded
        }

    def allowed(self):
        return self.allowed_from_snapshot(self.kernel.snapshot())

    def discovery_link(self, name):
        with self.lock:
            link = self.allowed().get(name)
            if link is None:
                raise ValueError("Optical discovery interface became unavailable or protected: " + name)
            return link

    def record_peer(self, name, peer):
        with self.lock:
            link = self.discovery_link(name)
            if not link["up"] or not link["carrier"]:
                return
            now = time.monotonic()
            self.peers = {
                key: row
                for key, row in self.peers.items()
                if row["interface"] != name
                or (row["localMac"] == link["mac"] and now - row["seenAt"] <= DISCOVERY_PEER_TIMEOUT)
            }
            key = f"{name}:{peer['rank']}:{peer['interface']}"
            self.peers[key] = {
                "interface": name,
                "peerRank": int(peer["rank"]),
                "peerSerial": peer["serial"],
                "peerInterface": peer["interface"],
                "peerMac": peer["mac"],
                "peerPort": int(peer["port"]),
                "localMac": link["mac"],
                "seenAt": now,
            }

    def start_discovery(self):
        links = self.allowed()
        if len(links) != 4:
            raise RuntimeError("需要四个非管理口 Thor 光口用于 TP=4 通信")
        for name, link in sorted(links.items()):
            if not link["up"]:
                self.changes.append({"kind": "up", "interface": name, "addresses": list(link["addresses"])})
                self.write_journal()
                self.kernel.up(name, True)
        for name in sorted(links):
            thread = threading.Thread(target=self.discover, args=(name,), daemon=True)
            thread.start()

    def discover(self, name):
        try:
            with socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.htons(ETHERTYPE)) as sock:
                sock.bind((name, 0))
                next_send = 0.0
                while not self.stop.is_set():
                    try:
                        if time.monotonic() >= next_send:
                            link = self.discovery_link(name)
                            if not link["up"] or not link["carrier"]:
                                self.stop.wait(0.2)
                                continue
                            source = bytes.fromhex(link["mac"].replace(":", ""))
                            payload = self.signed({
                                "serial": self.config["serial"],
                                "rank": self.rank,
                                "job": self.config["job"],
                                "interface": name,
                                "mac": source.hex(":"),
                                "port": self.config["port"],
                            })
                            frame_tail = source + struct.pack("!H", ETHERTYPE) + struct.pack("!H", len(payload)) + payload
                            dests = [bytes([255]) * 6]
                            for cand in [*arp_neighbor_macs(name), *list(getattr(self, "hint_macs", ()))]:
                                if cand not in dests:
                                    dests.append(cand)
                            for dest in dests:
                                if dest != source:
                                    sock.send(dest + frame_tail)
                            next_send = time.monotonic() + DISCOVERY_INTERVAL
                        if not select.select([sock], [], [], 0.2)[0]:
                            continue
                        packet, address = sock.recvfrom(4096)
                    except OSError as error:
                        if error.errno not in (errno.ENETDOWN, errno.ENETUNREACH, errno.ENOBUFS, errno.EAGAIN, errno.EINTR):
                            raise
                        self.stop.wait(0.2)
                        continue
                    if address[2] == socket.PACKET_OUTGOING or len(packet) < 50:
                        continue
                    length = struct.unpack_from("!H", packet, 14)[0]
                    try:
                        peer = self.decode(packet[16:16 + length])
                        if not IFACE.fullmatch(peer["interface"]) or peer["mac"] != packet[6:12].hex(":"):
                            continue
                    except (ValueError, KeyError):
                        continue
                    self.record_peer(name, peer)
        except Exception as error:
            with self.lock:
                self.discovery_errors[name] = str(error)
            print("Optical discovery", name, str(error), flush=True)

    def read_fec(self, name):
        fec_dir = self.config.get("fecDir")
        if not fec_dir:
            return None
        path = Path(fec_dir) / name
        if not path.exists():
            return None
        return path.read_text().strip()

    def write_fec(self, name, state):
        path = Path(self.config["fecDir"]) / name
        path.write_text("enable\n" if state == "enabled" else "disable\n")
        if path.read_text().strip() != state:
            raise ValueError(f"Thor BASE-R FEC write ({state}) was not applied on {name}")

    def wait_carrier(self, names, timeout_s):
        deadline = time.monotonic() + timeout_s
        while True:
            links = self.allowed()
            if all(links.get(n, {}).get("up") and links.get(n, {}).get("carrier") for n in names):
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.2)

    def set_link_mtu(self, name, requested):
        link = self.allowed().get(name)
        if link is None:
            raise ValueError("Invalid or protected optical interface")
        bounced = False
        try:
            self.kernel.mtu(name, requested)
        except OSError as error:
            # Tegra nvethernet returns -ENOMEM ("must be stopped to change its MTU")
            # or -EBUSY/-EPERM when SIOCSIFMTU/IFLA_MTU is attempted while netif_running.
            if error.errno not in (errno.EBUSY, errno.ENOMEM, errno.EPERM) or not link["up"]:
                raise
            bounced = True
            self.kernel.up(name, False)
            try:
                self.kernel.mtu(name, requested)
            finally:
                self.kernel.up(name, True)
        return bounced

    def set_effective_mtu(self, name, target):
        requested = target + MACSEC_OVERHEAD if target <= TARGET_MTU else target
        bounced_any = False
        actual = -1
        for _ in range(3):
            try:
                bounced_any = self.set_link_mtu(name, requested) or bounced_any
            except OSError as error:
                if error.errno != errno.EINVAL or requested == target:
                    raise
                requested = target
                bounced_any = self.set_link_mtu(name, requested) or bounced_any
            link = self.allowed().get(name)
            if link is None:
                raise ValueError("Optical interface became protected during MTU repair")
            actual = link["mtu"]
            if actual == target:
                return requested, bounced_any
            adjustment = target - actual
            if actual <= 0 or abs(adjustment) > 64:
                break
            requested += adjustment
        raise RuntimeError(f"光口 {name} MTU 自动修复未生效: 目标 {target}, 实际 {actual}")

    def ensure_nm_optical_guard(self, links):
        nm_conf = Path(self.config.get("nmConfDir", "/nm-conf"))
        if nm_conf.is_dir():
            guard = nm_conf / "95-lzc-mgbe-optical.conf"
            body = (
                "# Managed by LazyCat AI Pod — prevent NetworkManager from auto-creating DHCP\n"
                "# profiles, spoofing MAC addresses (unsupported by Tegra264 nvethernet), or\n"
                "# dropping static optical IPv4 addresses on transient carrier flaps.\n"
                "[main]\n"
                "no-auto-default=mgbe0_0,mgbe1_0,mgbe2_0,mgbe3_0\n\n"
                "[connection-lzc-mgbe-optical]\n"
                "match-device=interface-name:mgbe0_0;interface-name:mgbe1_0;interface-name:mgbe2_0;interface-name:mgbe3_0\n"
                "ethernet.cloned-mac-address=preserve\n\n"
                "[device-lzc-mgbe-optical]\n"
                "match-device=interface-name:mgbe0_0;interface-name:mgbe1_0;interface-name:mgbe2_0;interface-name:mgbe3_0\n"
                "ignore-carrier=1\n"
            ).encode()
            try:
                if not guard.exists() or guard.read_bytes() != body:
                    atomic_write(guard, body, 0o644)
            except OSError:
                pass
        for name, link in links.items():
            for cidr in list(link.get("addresses", [])):
                try:
                    if ipaddress.IPv4Interface(cidr).ip.is_link_local:
                        self.kernel.address(name, cidr, False)
                except (OSError, ValueError):
                    pass

    def heal_links(self):
        """Automatically repair Problem 1 (NO-CARRIER BASE-R FEC mismatch, DOWN state,
        low MTU, and post-bounce lzc_mgbe_zc FRP/MAC staleness) without manual intervention."""
        if self.plan:
            raise ValueError("Cannot heal optical links after applying IPv4 plan")
        links = self.allowed()
        if len(links) != 4:
            raise RuntimeError("需要四个非管理口 Thor 光口用于 TP=4 通信")
        self.ensure_nm_optical_guard(links)

        bounced = False
        for name, link in sorted(links.items()):
            if not link["up"]:
                self.changes.append({"kind": "up", "interface": name, "addresses": list(link["addresses"])})
                self.write_journal()
                self.kernel.up(name, True)
                bounced = True
            napi_dir = self.config.get("napiDir")
            if napi_dir and (Path(napi_dir) / name).exists():
                cur_napi = (Path(napi_dir) / name).read_text().strip()
                if cur_napi != "1":
                    self.changes.append({
                        "kind": "napi",
                        "interface": name,
                        "previousNAPI": cur_napi,
                        "requestedNAPI": "1",
                    })
                    self.write_journal()
                    (Path(napi_dir) / name).write_text("1")

        self.wait_carrier(sorted(links.keys()), timeout_s=2.0)
        links = self.allowed()
        for name in sorted(links):
            link = links[name]
            if not link["carrier"]:
                cur_fec = self.read_fec(name)
                if cur_fec not in ("enabled", "disabled"):
                    raise RuntimeError(f"光口 {name} 无物理载波且不支持 FEC 自动修复")
                if not any(c["kind"] == "fec" and c["interface"] == name for c in self.changes):
                    self.changes.append({
                        "kind": "fec",
                        "interface": name,
                        "previousFEC": cur_fec,
                        "previousUp": link["up"],
                    })
                    self.write_journal()
                opposite = "enabled" if cur_fec == "disabled" else "disabled"
                candidates = [opposite, cur_fec]
                if "enabled" not in candidates:
                    candidates.append("enabled")
                recovered = False
                for candidate_fec in candidates:
                    self.kernel.up(name, False)
                    try:
                        self.write_fec(name, candidate_fec)
                    finally:
                        self.kernel.up(name, True)
                    bounced = True
                    if self.wait_carrier([name], timeout_s=3.5):
                        for c in reversed(self.changes):
                            if c["kind"] == "fec" and c["interface"] == name:
                                c["requestedFEC"] = candidate_fec
                                break
                        self.write_journal()
                        recovered = True
                        break
                if not recovered:
                    raise RuntimeError(f"光口 {name} 无载波（NO-CARRIER），自动切换 BASE-R FEC 后仍未恢复，请检查光模块与交换机端口")

        # Ensure jumbo MTU 8966 on all 4 optical ports.
        links = self.allowed()
        for name in sorted(links):
            link = links[name]
            if link["mtu"] != TARGET_MTU:
                change = {
                    "kind": "mtu",
                    "interface": name,
                    "mtu": TARGET_MTU,
                    "previousMTU": link["mtu"],
                    "previousUp": link["up"],
                }
                self.changes.append(change)
                self.write_journal()
                req_mtu, mtu_bounced = self.set_effective_mtu(name, TARGET_MTU)
                change["requestedMTU"] = req_mtu
                self.write_journal()
                bounced = bounced or mtu_bounced

        if bounced:
            if not self.wait_carrier(sorted(links.keys()), timeout_s=6.0):
                raise RuntimeError("光口自动修复后等待载波稳定超时")

        # Ensure TMR zero-copy kernel module has fresh port MACs and intact FRP rules!
        links = self.allowed()
        if bounced or not self.tmr_checker(links):
            self.tmr_reloader()
            deadline = time.monotonic() + 3.0
            while not self.tmr_checker(self.allowed()):
                if time.monotonic() >= deadline:
                    raise RuntimeError("TMR 零拷贝驱动 (/dev/mgbe_zc) 重新初始化后未就绪")
                time.sleep(0.15)
            self.peers.clear()
        self.isolate_mgbe_irqs()

    def isolate_mgbe_irqs(self):
        intr_path = Path(self.config.get("procInterruptsPath", "/proc/interrupts"))
        irq_dir = Path(self.config.get("procIrqDir", "/proc/irq"))
        if not intr_path.is_file() or not irq_dir.is_dir():
            return
        try:
            for line in intr_path.read_text(errors="replace").splitlines():
                if "mgbe" not in line:
                    continue
                head = line.split(":", 1)[0].strip()
                if head.isdigit():
                    aff = irq_dir / head / "smp_affinity_list"
                    if aff.exists():
                        try:
                            aff.write_text("1-5\n")
                        except OSError:
                            pass
        except OSError:
            pass

    def configure_ipv4_arp_sysctl(self):
        conf_dir = self.config.get("ipv4ConfDir")
        if not conf_dir or not Path(conf_dir).is_dir():
            return
        targets = ["all", "mgbe0_0", "mgbe1_0", "mgbe2_0", "mgbe3_0"]
        desired = {"arp_ignore": "1", "arp_announce": "2", "rp_filter": "0"}
        for target in targets:
            for key, want in desired.items():
                path = Path(conf_dir) / target / key
                if not path.exists():
                    continue
                cur = path.read_text().strip()
                if cur != want:
                    self.changes.append({
                        "kind": "ipv4-sysctl",
                        "target": target,
                        "key": key,
                        "previousValue": cur,
                        "requestedValue": want,
                    })
                    self.write_journal()
                    path.write_text(want + "\n")

    def apply(self, plan):
        if self.plan:
            if self.plan != plan:
                raise ValueError("Network plan cannot change during a transaction")
            return
        if len(plan) != 4:
            raise ValueError("TP=4 requires four optical rail plans")
        allowed = self.allowed()
        snap = self.kernel.snapshot()
        peers = self.fresh_peers(snap)
        names = set()
        for row in plan:
            name = row["interface"]
            if name not in allowed or name in names:
                raise ValueError("Invalid or protected optical interface: " + str(name))
            names.add(name)
            local = ipaddress.IPv4Interface(row["localCIDR"])
            if not usable(row["localCIDR"]) or local.network.prefixlen > 29:
                raise ValueError("Invalid 4-node optical IPv4 CIDR: " + row["localCIDR"])
            if not 1500 <= row["mtu"] <= min(allowed[name]["mtu"], 9000):
                raise ValueError("Invalid probe MTU")
            row_peers = row.get("peers", [])
            if len(row_peers) != 3:
                raise ValueError("Each 4-node optical rail must specify 3 peer endpoints")
            seen_ranks = set()
            for p in row_peers:
                prank = int(p["peerRank"])
                pip = ipaddress.IPv4Address(p["peerIP"])
                if prank == self.rank or not (0 <= prank < 4) or prank in seen_ranks:
                    raise ValueError("Invalid peerRank in optical plan")
                seen_ranks.add(prank)
                if pip == local.ip or pip not in local.network:
                    raise ValueError("Peer IP outside rail subnet: " + str(pip))
                matched = [
                    fp for fp in peers
                    if fp["interface"] == name and fp["peerRank"] == prank and fp["peerInterface"] == name
                ]
                if len(matched) != 1 or int(p["peerPort"]) != matched[0]["peerPort"]:
                    raise ValueError(f"Optical rail {name} missing live authenticated peer rank {prank}")
            if row["localCIDR"] not in allowed[name]["addresses"]:
                for link in snap["interfaces"]:
                    if link["name"] != name and any(
                        ipaddress.IPv4Interface(a).network.overlaps(local.network)
                        for a in link["addresses"]
                    ):
                        raise ValueError("Optical subnet conflicts with an existing interface")
                for route in snap["routes"]:
                    network = ipaddress.IPv4Network(route["network"], strict=False)
                    if network.prefixlen and network.prefixlen < 32 and route["interface"] != name and network.overlaps(local.network):
                        raise ValueError("Optical subnet conflicts with an existing route")

        self.plan = plan
        self.configure_ipv4_arp_sysctl()

        for row in plan:
            name, cidr = row["interface"], row["localCIDR"]
            # Clean up stale low-MTU /32 optical auto-repair routes (Problem 2)
            # before running jumbo path verification!
            cur_routes = self.kernel.snapshot()["routes"]
            peer_ips = {p["peerIP"] for p in row["peers"]}
            for r in cur_routes:
                if r["interface"] == name and r["network"].endswith("/32"):
                    dst_ip = r["network"][:-3]
                    if dst_ip in peer_ips and 0 < r.get("mtu", 0) < row["mtu"] and (r.get("metric") in AUTO_ROUTE_METRICS or r.get("metric", 0) == 0):
                        change = {
                            "kind": "deleteStaleRoute",
                            "interface": name,
                            "peerIP": dst_ip,
                            "previousMTU": r["mtu"],
                            "previousMetric": r["metric"],
                        }
                        self.changes.append(change)
                        self.write_journal()
                        try:
                            self.kernel.route(name, dst_ip, r["mtu"], False, metric=r["metric"])
                        except OSError as err:
                            if err.errno != errno.ESRCH:
                                raise

            if cidr not in allowed[name]["addresses"]:
                self.kernel.check_address_free(name, cidr)
                change = {"kind": "address", "interface": name, "cidr": cidr}
                self.changes.append(change)
                self.write_journal()
                try:
                    self.kernel.address(name, cidr, True)
                except Exception:
                    self.changes.remove(change)
                    self.write_journal()
                    raise

            for p in row["peers"]:
                matched = next(
                    (fp for fp in peers if fp["interface"] == name and fp["peerRank"] == int(p["peerRank"]) and fp["peerInterface"] == name),
                    None,
                )
                if matched and matched.get("peerMac") and hasattr(self.kernel, "neighbor"):
                    try:
                        self.kernel.neighbor(name, p["peerIP"], matched["peerMac"])
                    except OSError:
                        pass

    def ensure_route(self, interface, peer_ip, mtu):
        previous = None
        prev_metric = OWNED_ROUTE_METRIC
        for route in self.kernel.snapshot()["routes"]:
            if route["network"] != peer_ip + "/32":
                continue
            if route["interface"] != interface:
                raise ValueError("Optical peer conflicts with an existing host route")
            if 0 < route.get("mtu", 0) <= mtu:
                return
            if route.get("metric") not in AUTO_ROUTE_METRICS:
                raise ValueError("Optical peer has a host route managed by another application")
            previous = route["mtu"]
            prev_metric = route["metric"]
        change = {"kind": "route", "interface": interface, "peerIP": peer_ip, "mtu": mtu, "metric": OWNED_ROUTE_METRIC}
        if previous is not None:
            change.update({"kind": "replaceRoute", "previousMTU": previous, "previousMetric": prev_metric})
            try:
                self.kernel.route(interface, peer_ip, previous, False, metric=prev_metric)
            except OSError:
                pass
        self.changes.append(change)
        self.write_journal()
        self.kernel.route(interface, peer_ip, mtu, True, replace=True, metric=OWNED_ROUTE_METRIC)

    def probe(self, row):
        local_ip = str(ipaddress.IPv4Interface(row["localCIDR"]).ip)
        min_verified_mtu = row["mtu"]
        for peer_info in row["peers"]:
            peer_ip = peer_info["peerIP"]
            peer_port = int(peer_info["peerPort"])
            peer_rank = int(peer_info["peerRank"])
            verified_mtu = None
            for mtu in dict.fromkeys([row["mtu"], 1500]):
                value = {"serial": self.config["serial"], "rank": self.rank, "job": self.config["job"], "padding": ""}
                value["padding"] = "0" * max(0, mtu - 28 - len(self.signed(value)))
                payload = self.signed(value).ljust(mtu - 28, b" ")
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                    sock.settimeout(0.8)
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, row["interface"].encode() + b"\0")
                    sock.setsockopt(socket.IPPROTO_IP, 10, 2)  # IP_PMTUDISC_DO
                    sock.bind((local_ip, 0))
                    try:
                        sock.sendto(payload, (peer_ip, peer_port))
                        response, source = sock.recvfrom(10000)
                    except (OSError, TimeoutError):
                        continue
                    if response == payload and source[0] == peer_ip:
                        if mtu < row["mtu"]:
                            self.ensure_route(row["interface"], peer_ip, mtu)
                        verified_mtu = mtu
                        break
            if verified_mtu is None:
                raise RuntimeError(f"光口 {row['interface']} → rank {peer_rank} ({peer_ip}) MTU 数据包验证失败")
            min_verified_mtu = min(min_verified_mtu, verified_mtu)

            request = self.signed({"serial": self.config["serial"], "rank": self.rank, "job": self.config["job"], "probe": True})
            with socket.socket() as sock:
                sock.settimeout(2.5)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, row["interface"].encode() + b"\0")
                sock.bind((local_ip, 0))
                sock.connect((peer_ip, peer_port))
                sock.sendall(struct.pack("!I", len(request)) + request)
                response = receive(sock, 4)
                peer = self.decode(receive(sock, struct.unpack("!I", response)[0]))
                if peer.get("localIP") != peer_ip or int(peer.get("rank", -1)) != peer_rank:
                    raise ValueError("TCP probe reached an unexpected peer identity")
                data = os.urandom(65536)
                sock.sendall(data)
                if receive(sock, len(data)) != data:
                    raise ValueError("TCP 64 KiB data echo verification failed")

        if not self.tmr_checker(self.allowed()):
            raise RuntimeError("TMR 零拷贝驱动 (/dev/mgbe_zc) 验证未就绪")
        return {**row, "mtu": min_verified_mtu, "tcpVerified": True}

    def record_file_write(self, path, data, mode=0o600):
        path = Path(path)
        existing = path.read_bytes() if path.exists() else None
        if str(path) not in self.saved_files:
            self.saved_files[str(path)] = base64.b64encode(existing).decode() if existing is not None else None
        self.file_hashes[str(path)] = hashlib.sha256(data).hexdigest()
        self.write_journal()
        atomic_write(path, data, mode=mode)

    def persist(self):
        if len(self.verified) != len(self.plan) or not self.plan:
            raise ValueError("Unverified network cannot be persisted")
        if self.persisted:
            return

        marker = "# Managed by GLM-5.3 EXLR8 K4 TP4 optical auto-repair\n"
        cluster_id = self.config["cluster"]

        # 1. Persist Netplan additions per optical interface (if any address/route/MTU was added).
        additions = {}
        for change in self.changes:
            if change["kind"] in ("address", "route", "replaceRoute", "mtu"):
                additions.setdefault(change["interface"], []).append(change)
        for name, changes in additions.items():
            path = self.netplan / f"99-glm-53-exlr8-k4-tp4-auto-{cluster_id}-{name}.yaml"
            existing = path.read_bytes() if path.exists() else None
            if existing is not None and not existing.startswith(marker.encode()):
                raise ValueError("Refusing to replace a Netplan file owned by another application")
            old = {"addresses": [], "routes": []}
            if existing:
                line = existing.decode().splitlines()[1]
                if not line.startswith("# State: "):
                    raise ValueError("Invalid application-owned Netplan state")
                old = json.loads(base64.b64decode(line[len("# State: "):]))
            addresses = sorted(set(old["addresses"] + [c["cidr"] for c in changes if c["kind"] == "address"]))
            mtu = next((c["requestedMTU"] for c in reversed(changes) if c["kind"] == "mtu" and "requestedMTU" in c), old.get("mtu"))
            routes = {c["peerIP"]: c for c in old["routes"]}
            routes.update({c["peerIP"]: c for c in changes if c["kind"] in ("route", "replaceRoute")})
            routes = list(routes.values())
            metadata = base64.b64encode(json.dumps({"addresses": addresses, "routes": routes, "mtu": mtu}).encode()).decode()
            text = (marker + "# State: " + metadata + "\nnetwork:\n  version: 2\n  ethernets:\n    " + name + ":\n"
                    + "      dhcp4: false\n      dhcp6: false\n      optional: true\n")
            if mtu is not None:
                text += f"      mtu: {mtu}\n"
            if addresses:
                text += "      addresses:\n" + "".join(f"        - {addr}\n" for addr in addresses)
            if routes:
                text += "      routes:\n"
                for r in routes:
                    text += (
                        f"        - to: {r['peerIP']}/32\n"
                        f"          scope: link\n"
                        f"          metric: {OWNED_ROUTE_METRIC}\n"
                        f"          mtu: {r['mtu']}\n"
                    )
            self.record_file_write(path, text.encode(), mode=0o600)

        # 2. Persist ARP flux & rp_filter sysctl settings for flat optical switch.
        sysctl_dir = self.config.get("sysctlDir")
        if sysctl_dir and any(c["kind"] == "ipv4-sysctl" for c in self.changes):
            spath = Path(sysctl_dir) / "99-glm-53-exlr8-k4-tp4-optical.conf"
            existing = spath.read_bytes() if spath.exists() else None
            if existing is not None and not existing.startswith(marker.encode()):
                raise ValueError("Refusing to replace an unrelated sysctl file")
            lines = [marker.rstrip("\n")]
            for target in ("all", "mgbe0_0", "mgbe1_0", "mgbe2_0", "mgbe3_0"):
                lines.append(f"net.ipv4.conf.{target}.arp_ignore = 1")
                lines.append(f"net.ipv4.conf.{target}.arp_announce = 2")
                lines.append(f"net.ipv4.conf.{target}.rp_filter = 0")
            self.record_file_write(spath, ("\n".join(lines) + "\n").encode(), mode=0o644)

        # 3. Persist repaired FEC settings via udev rule if any port required FEC healing.
        udev_dir = self.config.get("udevDir")
        fec_changes = [c for c in self.changes if c["kind"] == "fec" and c.get("requestedFEC") in ("enabled", "disabled")]
        if udev_dir and fec_changes:
            upath = Path(udev_dir) / f"99-glm-53-exlr8-k4-tp4-fec-{cluster_id}.rules"
            existing = upath.read_bytes() if upath.exists() else None
            if existing is not None and not existing.startswith(marker.encode()):
                raise ValueError("Refusing to replace an unrelated udev rule")
            by_iface = {c["interface"]: c["requestedFEC"] for c in fec_changes}
            rule_lines = [marker.rstrip("\n")]
            for name, fec_mode in sorted(by_iface.items()):
                attr_val = "enable" if fec_mode == "enabled" else "disable"
                rule_lines.append(
                    f'ACTION=="add", SUBSYSTEM=="net", KERNEL=="{name}", ATTR{{device/nvethernet/pcs_baser_fec}}="{attr_val}"'
                )
            self.record_file_write(upath, ("\n".join(rule_lines) + "\n").encode(), mode=0o644)

        self.persisted = True

    def is_owned_file(self, path):
        path = Path(path)
        cluster_id = self.config["cluster"]
        if path.parent == self.netplan and path.name.startswith(f"99-glm-53-exlr8-k4-tp4-auto-{cluster_id}-"):
            return True
        if self.config.get("sysctlDir") and path == Path(self.config["sysctlDir"]) / "99-glm-53-exlr8-k4-tp4-optical.conf":
            return True
        if self.config.get("udevDir") and path == Path(self.config["udevDir"]) / f"99-glm-53-exlr8-k4-tp4-fec-{cluster_id}.rules":
            return True
        return False

    def restore_files(self, files, hashes):
        for name, before in files.items():
            path = Path(name)
            if not self.is_owned_file(path):
                raise ValueError("Invalid rollback file path: " + name)
            if path.exists():
                current = path.read_bytes()
                if before is not None and current == base64.b64decode(before):
                    continue
                if hashlib.sha256(current).hexdigest() != hashes.get(name):
                    raise RuntimeError("Configuration file changed externally; rollback will not overwrite it: " + name)
            if before is None:
                path.unlink(missing_ok=True)
            else:
                atomic_write(path, base64.b64decode(before), 0o600)

    def undo(self, changes):
        errors = []
        reinit_tmr = False
        for row in reversed(changes):
            kind = row["kind"]
            if kind == "ipv4-sysctl":
                conf_dir = self.config.get("ipv4ConfDir")
                if conf_dir:
                    path = Path(conf_dir) / row["target"] / row["key"]
                    if path.exists() and path.read_text().strip() == row["requestedValue"]:
                        path.write_text(row["previousValue"] + "\n")
                continue
            if not IFACE.fullmatch(row.get("interface", "")):
                raise ValueError("Invalid rollback interface")
            name = row["interface"]
            try:
                if kind == "fec":
                    link = self.allowed().get(name)
                    if link is None:
                        raise ValueError("Protected optical rollback interface")
                    self.kernel.up(name, False)
                    try:
                        self.write_fec(name, row["previousFEC"])
                    finally:
                        if row.get("previousUp", True):
                            self.kernel.up(name, True)
                    reinit_tmr = True
                elif kind == "napi":
                    napi_dir = self.config.get("napiDir")
                    if napi_dir:
                        path = Path(napi_dir) / name
                        if path.exists() and path.read_text().strip() == row.get("requestedNAPI", "1"):
                            path.write_text(row["previousNAPI"])
                elif kind == "mtu":
                    link = self.allowed().get(name)
                    if link and link["mtu"] != row["previousMTU"]:
                        self.set_effective_mtu(name, row["previousMTU"])
                        reinit_tmr = True
                    link = self.allowed().get(name)
                    if link and link["up"] != row["previousUp"]:
                        self.kernel.up(name, row["previousUp"])
                        reinit_tmr = True
                elif kind == "address":
                    self.kernel.address(name, row["cidr"], False)
                elif kind == "route":
                    self.kernel.route(name, row["peerIP"], row["mtu"], False, metric=row.get("metric", OWNED_ROUTE_METRIC))
                elif kind == "replaceRoute":
                    self.kernel.route(name, row["peerIP"], row["mtu"], False, metric=row.get("metric", OWNED_ROUTE_METRIC))
                    self.kernel.route(name, row["peerIP"], row["previousMTU"], True, replace=True, metric=row.get("previousMetric", 19370))
                elif kind == "deleteStaleRoute":
                    self.kernel.route(name, row["peerIP"], row["previousMTU"], True, replace=True, metric=row["previousMetric"])
                elif kind == "up":
                    link = self.allowed().get(name)
                    if link and sorted(link["addresses"]) == sorted(row.get("addresses", [])):
                        self.kernel.up(name, False)
                        reinit_tmr = True
            except OSError as error:
                if error.errno not in (errno.EADDRNOTAVAIL, errno.ESRCH, errno.ENODEV):
                    errors.append(str(error))
        if reinit_tmr:
            try:
                self.tmr_reloader()
            except Exception:
                pass
        if errors:
            raise RuntimeError("Rollback failed: " + "; ".join(errors))

    def rollback(self):
        self.undo(self.changes)
        self.restore_files(self.saved_files, self.file_hashes)
        self.changes = []
        self.saved_files = {}
        self.file_hashes = {}
        self.finished = True
        self.write_journal()

    def close(self):
        for stream in getattr(self, "compatibility_locks", []):
            try:
                stream.close()
            except Exception:
                pass
        if getattr(self, "state_lock", None) is not None:
            try:
                self.state_lock.close()
            except Exception:
                pass

    def action(self, value):
        with self.lock:
            act = value["action"]
            if act == "snapshot":
                for raw_mac in (value.get("peerMacs") or []):
                    cleaned = str(raw_mac).replace(":", "").strip()
                    if len(cleaned) == 12:
                        try:
                            mb = bytes.fromhex(cleaned)
                            if mb not in self.hint_macs:
                                self.hint_macs.append(mb)
                        except ValueError:
                            pass
                return self.snapshot()
            if act == "heal_links":
                self.heal_links()
                return self.snapshot()
            if act == "reset_discovery":
                if self.plan:
                    raise ValueError("Cannot reset optical discovery after applying a plan")
                self.peers.clear()
            elif act == "rollback":
                self.rollback()
            elif act == "apply":
                self.apply(value["plan"])
            elif act == "verify":
                row = self.plan[value["index"]]
                if not any(r["interface"] == row["interface"] for r in self.verified):
                    self.verified.append(self.probe(row))
            elif act == "persist":
                self.persist()
            elif act == "finish":
                if not self.persisted:
                    raise ValueError("Network transaction has not been persisted")
                self.finished = True
                self.write_journal()
            else:
                raise ValueError("Unknown network action: " + str(act))
            return self.snapshot()


def receive(sock, size):
    if not 0 <= size <= 65536:
        raise ValueError("Invalid probe length")
    result = bytearray()
    while len(result) < size:
        chunk = sock.recv(size - len(result))
        if not chunk:
            raise EOFError("Incomplete optical probe")
        result.extend(chunk)
    return bytes(result)


def serve(config):
    tx = Transaction(config)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            try:
                path = urlsplit(self.path)
                if path.path == "/health":
                    result = {"ok": True}
                elif path.path.startswith("/action/"):
                    encoded = path.path[len("/action/"):]
                    query = parse_qs(path.query)
                    stamp = query["time"][0]
                    signature = query["sig"][0]
                    expected = hmac.new(tx.secret, (stamp + ":" + encoded).encode(), hashlib.sha256).hexdigest()
                    if abs(time.time() - int(stamp)) > 120 or not hmac.compare_digest(signature, expected):
                        raise ValueError("Invalid network action signature")
                    value = json.loads(base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4)))
                    result = tx.action(value)
                else:
                    raise ValueError("Unknown endpoint")
                result = {"ok": True, **result}
            except Exception as error:
                result = {"ok": False, "error": str(error)}
            data = json.dumps(result).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    class Server(ThreadingHTTPServer):
        def get_request(self):
            sock, address = super().get_request()
            sock.settimeout(3)
            return sock, address

    class Multiplexer(Server):
        def finish_request(self, sock, address):
            if sock.recv(1, socket.MSG_PEEK) != b"\0":
                return super().finish_request(sock, address)
            try:
                tx.decode(receive(sock, struct.unpack("!I", receive(sock, 4))[0]))
                response = tx.signed({
                    "serial": config["serial"],
                    "rank": tx.rank,
                    "job": config["job"],
                    "localIP": sock.getsockname()[0],
                })
                sock.sendall(struct.pack("!I", len(response)) + response)
                sock.sendall(receive(sock, 65536))
            except (OSError, ValueError, EOFError):
                pass

    server = Multiplexer(("0.0.0.0", config["port"]), Handler)
    try:
        tx.start_discovery()
    except Exception:
        tx.rollback()
        server.server_close()
        raise

    def udp():
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.bind(("0.0.0.0", config["port"]))
            sock.setsockopt(socket.IPPROTO_IP, 8, 1)  # IP_PKTINFO
            sock.setsockopt(socket.IPPROTO_IP, 10, 2)
            sock.settimeout(0.5)
            while not tx.stop.is_set():
                try:
                    data, ancillary, _, address = sock.recvmsg(10000, 128)
                    tx.decode(data.rstrip(b" "))
                    sock.sendmsg([data], ancillary, 0, address)
                except (OSError, ValueError):
                    continue

    threading.Thread(target=udp, daemon=True).start()

    def terminate(*_):
        tx.stop.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)

    def watchdog():
        if not tx.stop.wait(config.get("lifetime", 240)):
            terminate()

    threading.Thread(target=watchdog, daemon=True).start()
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        with tx.lock:
            if not tx.finished:
                tx.rollback()
        tx.stop.set()
        tx.close()
        server.server_close()


if __name__ == "__main__":
    serve(json.loads(os.environ.get("GLM53_K4_TP4_NETWORK_CONFIG") or os.environ["DSV41_TP4_NETWORK_CONFIG"]))
