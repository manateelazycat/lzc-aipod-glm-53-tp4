import errno
import importlib.util
from pathlib import Path
import tempfile
import unittest

HELPER_PATH = Path(__file__).resolve().parents[1] / "internal" / "lpk" / "network_helper.py"
spec = importlib.util.spec_from_file_location("network_helper", HELPER_PATH)
network_helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(network_helper)


class FakeKernel:
    def __init__(self, carrier_on_fec="enabled"):
        self.carrier_on_fec = carrier_on_fec
        self.fec = {f"mgbe{i}_0": ("disabled" if i == 0 else "enabled") for i in range(4)}
        self.ifaces = {
            "enP2p1s0": {
                "name": "enP2p1s0",
                "index": 1,
                "mac": "3c:6d:66:00:00:01",
                "mtu": 1500,
                "up": True,
                "carrier": True,
                "addresses": ["192.168.1.160/24"],
            }
        }
        for i in range(4):
            name = f"mgbe{i}_0"
            self.ifaces[name] = {
                "name": name,
                "index": 2 + i,
                "mac": f"3c:6d:66:c1:03:0{i + 1}",
                "mtu": 1500 if i == 0 else 8966,
                "up": i != 1,
                "carrier": (self.fec[name] == carrier_on_fec) and (i != 1),
                "addresses": [f"10.160.{i}.1/30"],
            }
        self.routes = [
            {"network": "0.0.0.0/0", "interface": "enP2p1s0", "metric": 100, "mtu": 0},
            {"network": "192.168.100.2/32", "interface": "mgbe0_0", "metric": 19370, "mtu": 1500},
        ]
        self.neighbors = []

    def snapshot(self):
        return {
            "interfaces": [
                {**v, "addresses": list(v["addresses"])}
                for v in self.ifaces.values()
            ],
            "routes": [dict(r) for r in self.routes],
        }

    def up(self, interface, enabled):
        self.ifaces[interface]["up"] = bool(enabled)
        self.ifaces[interface]["carrier"] = bool(enabled) and (self.fec[interface] == self.carrier_on_fec)

    def mtu(self, interface, value):
        if self.ifaces[interface]["up"]:
            raise OSError(errno.ENOMEM, "Cannot allocate memory")
        # Simulate Tegra MGBE subtracting 34-byte MACsec overhead!
        self.ifaces[interface]["mtu"] = value - 34 if value >= 1500 else value

    def address(self, interface, cidr, add):
        addrs = self.ifaces[interface]["addresses"]
        if add and cidr not in addrs:
            addrs.append(cidr)
        elif not add and cidr in addrs:
            addrs.remove(cidr)

    def check_address_free(self, interface, cidr):
        return

    def route(self, interface, peer, mtu, add, replace=False, metric=19372):
        net = peer + "/32"
        self.routes = [r for r in self.routes if not (r["network"] == net and r["interface"] == interface)]
        if add:
            self.routes.append({"network": net, "interface": interface, "metric": metric, "mtu": mtu})

    def neighbor(self, interface, peer, mac):
        self.neighbors.append((interface, peer, mac))


class NetworkHelperTests(unittest.TestCase):
    def test_heal_links_problem1_and_apply_problem2_and_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fec_dir = root / "fec"
            napi_dir = root / "napi"
            ipv4_conf = root / "ipv4"
            fec_dir.mkdir()
            napi_dir.mkdir()
            for target in ("all", "mgbe0_0", "mgbe1_0", "mgbe2_0", "mgbe3_0"):
                (ipv4_conf / target).mkdir(parents=True)
                (ipv4_conf / target / "arp_ignore").write_text("0\n")
                (ipv4_conf / target / "arp_announce").write_text("0\n")
                (ipv4_conf / target / "rp_filter").write_text("2\n")

            fake = FakeKernel(carrier_on_fec="enabled")

            for i in range(4):
                name = f"mgbe{i}_0"
                (fec_dir / name).write_text(fake.fec[name] + "\n")
                (napi_dir / name).write_text("0\n")

            tmr_ready = {"ok": False, "reloads": 0}

            def tmr_checker(links):
                return tmr_ready["ok"] and all(v["up"] and v["carrier"] for v in links.values())

            def tmr_reloader():
                tmr_ready["reloads"] += 1
                tmr_ready["ok"] = True

            serials = ["S0", "S1", "S2", "S3"]
            cfg = {
                "serial": "S2",
                "rank": 2,
                "clusterSerials": serials,
                "managementIP": "192.168.1.160",
                "job": "job123",
                "cluster": " deadbeefcafe".strip(),
                "secret": "0123456789abcdef" * 4,
                "port": 30600,
                "stateDir": str(root / "state"),
                "sharedLockDir": str(root / "lock"),
                "netplanDir": str(root / "netplan"),
                "sysctlDir": str(root / "sysctl"),
                "udevDir": str(root / "udev"),
                "fecDir": str(fec_dir),
                "napiDir": str(napi_dir),
                "ipv4ConfDir": str(ipv4_conf),
                "driverSignatureRequired": False,
                "hardwareSignatureRequired": False,
            }
            tx = network_helper.Transaction(cfg, kernel=fake, tmr_checker=tmr_checker, tmr_reloader=tmr_reloader)
            self.addCleanup(tx.close)

            # Emulate Tegra nvethernet pcs_baser_fec sysfs attribute ("enable" -> "enabled")
            def fake_write_fec(name, state):
                assert not fake.ifaces[name]["up"], "FEC change requires link down"
                fake.fec[name] = state
                (fec_dir / name).write_text(state + "\n")
            tx.write_fec = fake_write_fec

            snap = tx.action({"action": "heal_links"})
            self.assertTrue(snap["tmrReady"])
            self.assertGreaterEqual(tmr_ready["reloads"], 1)
            for i in range(4):
                name = f"mgbe{i}_0"
                self.assertEqual(fake.fec[name], "enabled")
                self.assertTrue(fake.ifaces[name]["carrier"])
                self.assertEqual(fake.ifaces[name]["mtu"], 8966)

            # Record authenticated 4-node switch sightings and apply /24 plan (Problem 2)
            for rail in range(4):
                name = f"mgbe{rail}_0"
                for prank in (0, 1, 3):
                    tx.record_peer(name, {
                        "rank": prank,
                        "serial": serials[prank],
                        "interface": name,
                        "mac": f"3c:6d:66:c1:0{prank + 1}:0{rail + 1}",
                        "port": 30600,
                    })

            plan = []
            for rail in range(4):
                name = f"mgbe{rail}_0"
                plan.append({
                    "interface": name,
                    "localCIDR": f"192.168.{100 + rail}.3/24",
                    "mtu": 8966,
                    "peers": [
                        {"peerRank": 0, "peerIP": f"192.168.{100 + rail}.1", "peerPort": 30600},
                        {"peerRank": 1, "peerIP": f"192.168.{100 + rail}.2", "peerPort": 30600},
                        {"peerRank": 3, "peerIP": f"192.168.{100 + rail}.4", "peerPort": 30600},
                    ],
                })
            tx.action({"action": "apply", "plan": plan})
            # Stale /32 mtu 1500 route must be deleted!
            self.assertFalse(any(r["network"] == "192.168.100.2/32" for r in fake.routes))
            self.assertIn("192.168.100.3/24", fake.ifaces["mgbe0_0"]["addresses"])
            # Management interface untouched!
            self.assertEqual(fake.ifaces["enP2p1s0"]["addresses"], ["192.168.1.160/24"])
            self.assertEqual((ipv4_conf / "mgbe0_0" / "arp_ignore").read_text().strip(), "1")

            # Rollback must cleanly undo all mutations and restore stale route + FEC!
            tx.action({"action": "rollback"})
            self.assertNotIn("192.168.100.3/24", fake.ifaces["mgbe0_0"]["addresses"])
            self.assertTrue(any(r["network"] == "192.168.100.2/32" and r["mtu"] == 1500 for r in fake.routes))
            self.assertEqual(fake.fec["mgbe0_0"], "disabled")
            self.assertEqual((ipv4_conf / "mgbe0_0" / "arp_ignore").read_text().strip(), "0")

    def test_kernel_route_del_matches_any_protocol_and_scope_nowhere(self):
        import socket
        import struct
        from unittest import mock

        captured = []

        class SpyKernel(network_helper.Kernel):
            def request(self, kind, body, flags=0x301):
                captured.append((kind, body, flags))
                return []

        k = SpyKernel()
        with mock.patch.object(socket, "if_nametoindex", return_value=7):
            k.route("mgbe0_0", "192.168.100.1", 1500, False, metric=19371)
        self.assertEqual(len(captured), 1)
        kind, body, flags = captured[0]
        self.assertEqual(kind, 25)  # RTM_DELROUTE
        self.assertEqual(flags, 5)
        hdr = struct.unpack_from("BBBBBBBBI", body)
        # family=AF_INET(2), dst_len=32, table=254, protocol=0(RTPROT_UNSPEC), scope=255(RT_SCOPE_NOWHERE), type=0(RTN_UNSPEC)
        self.assertEqual(hdr, (socket.AF_INET, 32, 0, 0, 254, 0, 255, 0, 0))
        attrs = network_helper.attributes(body[12:])
        self.assertNotIn(8, attrs)  # RTA_METRICS omitted on delete


if __name__ == "__main__":
    unittest.main()
