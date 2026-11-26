import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("glm53_run", Path(__file__).with_name("run.py"))
run_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_mod)


class RunHelperTests(unittest.TestCase):
    def test_validate_ip_list(self):
        ips = run_mod.validate_ip_list("192.168.100.1,192.168.100.2,192.168.100.3,192.168.100.4", 4, "FLEET_CTRL_IPS")
        self.assertEqual(len(ips), 4)
        with self.assertRaises(ValueError):
            run_mod.validate_ip_list("192.168.100.1,192.168.100.1,192.168.100.3,192.168.100.4", 4, "FLEET_CTRL_IPS")
        with self.assertRaises(ValueError):
            run_mod.validate_ip_list("8.8.8.8,192.168.100.2,192.168.100.3,192.168.100.4", 4, "FLEET_CTRL_IPS")

    def test_compute_cap_rows(self):
        self.assertEqual(run_mod.compute_cap_rows(442354), 442368)
        self.assertEqual(run_mod.compute_cap_rows(4096) % 64, 0)
        self.assertGreaterEqual(run_mod.compute_cap_rows(4096), 4096 + 14)

    def test_pure_quality_enforced(self):
        self.assertEqual(run_mod.ENGINE_BASE_ENV["GR8_MOE_UNION_CAP"], "0")
        self.assertEqual(run_mod.ENGINE_BASE_ENV["GR8_KV4_TC"], "1")


if __name__ == "__main__":
    unittest.main()
