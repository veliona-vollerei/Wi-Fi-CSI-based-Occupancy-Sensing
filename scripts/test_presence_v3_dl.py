"""Unit and artifact audit tests for Presence Detection v3 (5 Deep Learning architectures + ONNX + OOD)."""
from __future__ import annotations

import base64
import hashlib
import json
import unittest
from pathlib import Path

import numpy as np
import torch

import csi_viewer as viewer
from csi_tensor_v3 import (
    HEADER_BYTES,
    MAGIC_V1,
    compute_packet_channels,
    packets_to_window_tensors,
    parse_csi_384,
    synthesize_fan_machine_iq,
)
from dl_models_v3 import MODEL_REGISTRY
from predict_presence_v3_dl import MODEL_ORDER, PresenceV3Predictor

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "presence_v3_dl"
PROC_DIR = ROOT / "processed" / "presence_v3_dl"


def _load_sample_real_window() -> list[tuple[int, bytes, int]]:
    sess = ROOT / "raw" / "additional_sessions" / "20261014T214801Z_occupied_f4203a"
    meta = json.loads((sess / "metadata.json").read_text(encoding="utf-8"))
    left = int(meta["interval"]["start_ns"])
    pkts = []
    with (sess / "packets.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            t = int(r["host_rx_monotonic_ns"])
            if left <= t < left + 3_000_000_000 and r.get("packet_type") == "csi" and r.get("csi_len_bytes") == 384:
                pkts.append((t, base64.b64decode(r["datagram_b64"]), int(r.get("rssi_dbm", -30))))
    return pkts


class PresenceV3DLTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample_packets = _load_sample_real_window()

    def test_raw_dataset_sha256_untouched(self):
        records = json.loads((ROOT / "DATASET_SHA256.json").read_text(encoding="utf-8"))
        for item in records:
            p = ROOT / item["path"]
            self.assertTrue(p.exists(), f"Missing raw file: {p}")
            self.assertEqual(p.stat().st_size, item["bytes"])
            with p.open("rb") as h:
                digest = hashlib.file_digest(h, "sha256").hexdigest()
            self.assertEqual(digest, item["sha256"], f"SHA256 mismatch on {item['path']}")

    def test_cfo_phase_cancellation_and_dt_invariance(self):
        rng = np.random.default_rng(7)
        imag = rng.normal(0.0, 12.0, size=(30, 192)).astype(np.float32)
        real = rng.normal(0.0, 12.0, size=(30, 192)).astype(np.float32)
        ch_base = compute_packet_channels(imag, real)

        # Rotate every packet t by a random per-packet CFO/SFO phase offset theta_t in [-pi, pi]
        theta = rng.uniform(-np.pi, np.pi, size=(30, 1)).astype(np.float32)
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        real_rot = real * cos_t - imag * sin_t
        imag_rot = real * sin_t + imag * cos_t
        ch_rot = compute_packet_channels(imag_rot, real_rot)

        # All 4 channels (detrended amp, delta amp, conjugate phase dispersion, spectral profile) must be CFO-invariant!
        np.testing.assert_allclose(ch_base, ch_rot, rtol=1e-4, atol=1e-4)

        # Verify wrong payload length is rejected
        bad_pkt = bytes.fromhex("010011c5") + bytes(16) + bytes(128)
        with self.assertRaises(ValueError):
            parse_csi_384(bad_pkt)

        # Verify dt_rel mean across valid steps is 1.0 regardless of packet rate (25 vs 80 packets)
        for n_pkt in (25, 80):
            pkts = [
                (i * int(3_000_000_000 / n_pkt), self.sample_packets[i % len(self.sample_packets)][1], -28)
                for i in range(n_pkt)
            ]
            out = packets_to_window_tensors(pkts)
            valid = out["mask"] > 0.5
            self.assertAlmostEqual(float(out["dt_rel"][valid].mean()), 1.0, places=2)

    def test_all_five_dl_artifacts_and_onnx_parity(self):
        manifest = json.loads((MODEL_DIR / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(set(manifest["models"].keys()), set(MODEL_ORDER))

        for mname in MODEL_ORDER:
            self.assertTrue((MODEL_DIR / f"Presence_v3__{mname}.pt").exists())
            self.assertTrue((MODEL_DIR / f"Presence_v3__{mname}.onnx").exists())
            pred_onnx = PresenceV3Predictor(arch=mname, backend="onnx").predict_packets(self.sample_packets)
            pred_torch = PresenceV3Predictor(arch=mname, backend="torch").predict_packets(self.sample_packets)

            self.assertAlmostEqual(pred_onnx["p_empty"] + pred_onnx["p_occupied"], 1.0, places=6)
            self.assertAlmostEqual(pred_onnx["confidence"], max(pred_onnx["p_empty"], pred_onnx["p_occupied"]), places=6)
            self.assertAlmostEqual(pred_onnx["p_occupied"], pred_torch["p_occupied"], places=3)
            self.assertIn(pred_onnx["prediction"], (0, 1))

        ens = PresenceV3Predictor(arch="ensemble", backend="onnx").predict_packets(self.sample_packets)
        self.assertEqual(len(ens["per_model_p_occupied"]), 5)
        self.assertEqual(ens["ood_status"], "IN_RANGE")

    def test_deepsvdd_vae_flags_corrupted_rf_ood(self):
        predictor = PresenceV3Predictor(arch="DeepSVDD_VAE_OOD", backend="onnx")
        clean_res = predictor.predict_packets(self.sample_packets)
        self.assertEqual(clean_res["ood_status"], "IN_RANGE")

        # Inject severe synthetic RF glitch / alternating saturated rails across subcarriers
        rng = np.random.default_rng(99)
        corrupted = []
        for idx, (t, raw, rssi) in enumerate(self.sample_packets):
            header = bytearray(raw[:20])
            payload = rng.choice([-127, 127], size=384).astype(np.int8).tobytes()
            corrupted.append((t, bytes(header) + payload, rssi))
        ood_res = predictor.predict_packets(corrupted)
        self.assertGreater(ood_res["ood_score"], clean_res["ood_score"] * 3.0)
        self.assertEqual(ood_res["ood_status"], "OUT OF DISTRIBUTION")

    def test_realtime_v3_engine_and_bridge_compat(self):
        import time
        import realtime_node1 as rt
        import live_bridge as bridge
        from fastapi.testclient import TestClient

        # Verify v3 5-DL Ensemble is now the default when no version argument is passed!
        artifacts, train = rt.load_assets()
        self.assertIn("Presence_v3_DL", artifacts)
        eng = rt.Engine(artifacts, train)
        for _ in range(6):
            row = eng.window(self.sample_packets)
        self.assertEqual(row["feature_status"], "OK")
        self.assertEqual(row["ood_status"], "IN_RANGE")
        self.assertIn(row["prediction"], (0, 1))
        self.assertIn("5-DL Ensemble", row["model_name"])
        self.assertEqual(len(row["dl_votes"]), 5)

        hub = bridge.Hub()
        hub.status({"kind": "packet", "at": time.monotonic()})
        hub.window(row)
        snap = hub.snapshot()
        self.assertIn(snap["state"], ("EMPTY", "OCCUPIED"))
        self.assertAlmostEqual(snap["p_empty"] + snap["p_occupied"], 1.0, places=5)
        self.assertEqual(len(snap["dl_votes"]), 5)
        self.assertIsNotNone(snap["ood_score"])

        # Verify static 3D web dist is mounted and served at GET /
        with TestClient(bridge.app) as client:
            resp = client.get("/")
            self.assertEqual(resp.status_code, 200)
            self.assertIn("text/html", resp.headers.get("content-type", ""))

    def test_fan_machine_interference_rejected_as_empty(self):
        # Load a real EMPTY ESP32 window and inject rotating fan / motor micro-Doppler interference
        empty_sess = ROOT / "raw" / "additional_sessions" / "20261014T220707Z_empty_76b437"
        meta = json.loads((empty_sess / "metadata.json").read_text(encoding="utf-8"))
        left = int(meta["interval"]["start_ns"])
        raw_pkts = []
        with (empty_sess / "packets.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                t = int(r["host_rx_monotonic_ns"])
                if left <= t < left + 3_000_000_000 and r.get("packet_type") == "csi" and r.get("csi_len_bytes") == 384:
                    raw_pkts.append((t, base64.b64decode(r["datagram_b64"]), int(r.get("rssi_dbm", -30))))

        ts_arr = np.array([p[0] for p in raw_pkts], dtype=np.int64)
        iq_list = []
        for _, raw_b, _ in raw_pkts:
            im, re, _, _ = parse_csi_384(raw_b)
            iq_list.append(np.stack([im, re], axis=-1).astype(np.int8))
        w_iq = np.stack(iq_list, axis=0)

        predictor = PresenceV3Predictor(arch="ensemble", backend="onnx")
        rng = np.random.default_rng(1234)
        for mode in (0, 1, 2):
            fan_iq = synthesize_fan_machine_iq(w_iq, ts_arr, rng, mode=mode)
            fan_pkts = []
            for idx, (t, raw_b, rssi) in enumerate(raw_pkts):
                payload = fan_iq[idx].astype(np.int8).tobytes()
                fan_pkts.append((t, raw_b[:HEADER_BYTES] + payload, rssi))
            res = predictor.predict_packets(fan_pkts)
            self.assertEqual(res["prediction"], 0, f"Fan mode {mode} falsely triggered OCCUPIED: {res}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
