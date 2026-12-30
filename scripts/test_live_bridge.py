import os
import tempfile
import time
import unittest
from pathlib import Path

os.environ["CSI_DISABLE_WORKER"] = "1"
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

import live_bridge as bridge
from fastapi.testclient import TestClient
from network_utils import WindowsIcmpPinger, detect_laptop_ipv4, is_valid_ipv4, load_network_config, save_network_config


class BridgeTests(unittest.TestCase):
    def setUp(self):
        bridge.hub = bridge.Hub()

    def row(self, **changes):
        r = dict(
            timestamp="2026-10-13T00:00:00Z",
            prediction=1,
            p_empty=0.06,
            p_occupied=0.94,
            confidence=0.94,
            stable_state="CÓ NGƯỜI",
            packet_count_384=30,
            packet_rate=10.0,
            feature_status="OK",
            ood_status="IN_RANGE",
        )
        r.update(changes)
        return r

    def online(self, **changes):
        bridge.hub.status({"kind": "packet", "at": time.monotonic(), "source_ip": "192.168.0.12"})
        bridge.hub.window(self.row(**changes))

    def test_initial_no_csi(self):
        self.assertEqual(bridge.hub.snapshot()["state"], "OFFLINE")

    def test_prediction_ood_low_packet_and_errors(self):
        self.online()
        s = bridge.hub.snapshot()
        self.assertEqual(s["state"], "OCCUPIED")
        self.assertEqual(s["confidence"], 0.94)
        self.assertEqual(s["traffic"]["target"], "192.168.0.12")
        self.assertNotEqual(s["traffic"]["target"], "192.168.1.137")

        self.online(ood_status="OUT OF DISTRIBUTION")
        self.assertEqual(bridge.hub.snapshot()["state"], "OOD")
        self.assertIsNone(bridge.hub.snapshot()["stable_state"])

        self.online(packet_count_384=23, feature_status="INSUFFICIENT_PACKETS", prediction=None)
        s = bridge.hub.snapshot()
        self.assertEqual(s["state"], "CALIBRATING")
        self.assertIsNone(s["confidence"])

        for state in ["MODEL_ERROR", "TRAFFIC_ERROR"]:
            bridge.hub.status({"kind": "error", "state": state, "detail": "test"})
            s = bridge.hub.snapshot()
            self.assertEqual(s["state"], state)
            self.assertIsNone(s["prediction"])

    def test_offline_at_six_seconds_clears_stale(self):
        self.online()
        now = bridge.hub.last_packet
        self.assertEqual(bridge.hub.snapshot(now + 5.9)["state"], "OCCUPIED")
        s = bridge.hub.snapshot(now + 6)
        self.assertEqual(s["state"], "OFFLINE")
        self.assertIsNone(s["confidence"])
        self.assertIsNone(s["stable_state"])

    def test_rest_and_websocket(self):
        with TestClient(bridge.app) as client:
            self.assertEqual(client.get("/api/status").json()["state"], "OFFLINE")
            with client.websocket_connect("/ws") as ws:
                self.assertEqual(ws.receive_json()["node_id"], 1)
            self.assertEqual(client.post("/api/stop").status_code, 403)

    def test_network_config_and_windows_icmp_pinger(self):
        lap_ip = detect_laptop_ipv4()
        self.assertTrue(is_valid_ipv4(lap_ip))

        with tempfile.TemporaryDirectory() as td:
            cfg_file = Path(td) / "net.json"
            saved = save_network_config({"laptop_ip": "auto", "esp32_ip": "192.168.0.12", "password": "secret"}, cfg_file)
            self.assertEqual(saved["resolved_esp32_ip"], "192.168.0.12")
            self.assertNotIn("password", cfg_file.read_text(encoding="utf-8"))
            loaded = load_network_config(cfg_file)
            self.assertEqual(loaded["udp_port"], 5005)

        with WindowsIcmpPinger(timeout_ms=300) as pinger:
            res = pinger.ping_once("127.0.0.1")
            self.assertTrue(res["reply_ok"])
            self.assertFalse(res["timed_out"])


if __name__ == "__main__":
    unittest.main()
