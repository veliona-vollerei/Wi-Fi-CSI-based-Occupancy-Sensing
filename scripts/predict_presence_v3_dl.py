"""CLI & Realtime Inference helper for Presence Detection v3 Deep Learning models.

Supports all 5 DL architectures (plus soft-voting 5-model DL ensemble) on either
ONNX Runtime (default, ultra-fast single-thread CPU) or PyTorch CPU.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import onnxruntime as ort
import torch

from csi_tensor_v3 import packets_to_window_tensors
from dl_models_v3 import DeepSVDD_VAE_OOD, MODEL_REGISTRY

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "presence_v3_dl"
MODEL_ORDER = [
    "ModernTCN_SE_Attn",
    "CfC_ContinuousRNN",
    "TinyPatchConformer",
    "CSI_MAE_Classifier",
    "DeepSVDD_VAE_OOD",
]
LABELS = {0: "KHÔNG CÓ NGƯỜI", 1: "CÓ NGƯỜI"}


def _softmax_prob_occupied(logits_2d: np.ndarray) -> float:
    l0, l1 = float(logits_2d[0, 0]), float(logits_2d[0, 1])
    m = max(l0, l1)
    e0, e1 = np.exp(l0 - m), np.exp(l1 - m)
    return float(e1 / (e0 + e1))


class PresenceV3Predictor:
    """Unified single-model or 5-model ensemble predictor with DeepSVDD OOD scoring."""

    def __init__(self, arch: str = "ensemble", backend: str = "onnx"):
        if arch != "ensemble" and arch not in MODEL_ORDER:
            raise ValueError(f"Unsupported arch '{arch}'. Choose from {MODEL_ORDER + ['ensemble']}")
        self.arch = arch
        self.names = list(MODEL_ORDER) if arch == "ensemble" else [arch]
        # Always load DeepSVDD_VAE_OOD sidecar if available for principled OOD detection
        self.ood_threshold = 10.0
        manifest_path = MODEL_DIR / "manifest.json"
        if manifest_path.exists():
            mf = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.ood_threshold = float(
                mf.get("models", {}).get("DeepSVDD_VAE_OOD", {}).get("ood_threshold", 10.0)
            )

        use_onnx = backend == "onnx" and all((MODEL_DIR / f"Presence_v3__{n}.onnx").exists() for n in self.names)
        self.backend = "onnx" if use_onnx else "torch"
        self.runners = {}
        self.svdd_runner = None

        if self.backend == "onnx":
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            for n in self.names:
                p = MODEL_DIR / f"Presence_v3__{n}.onnx"
                self.runners[n] = (
                    MODEL_REGISTRY[n].model_type,
                    ort.InferenceSession(str(p), sess_options=opts, providers=["CPUExecutionProvider"]),
                )
            svdd_onnx = MODEL_DIR / "Presence_v3__DeepSVDD_VAE_OOD.onnx"
            if "DeepSVDD_VAE_OOD" in self.runners:
                self.svdd_runner = self.runners["DeepSVDD_VAE_OOD"][1]
            elif svdd_onnx.exists():
                self.svdd_runner = ort.InferenceSession(
                    str(svdd_onnx), sess_options=opts, providers=["CPUExecutionProvider"]
                )
        else:
            for n in self.names:
                ckpt = torch.load(MODEL_DIR / f"Presence_v3__{n}.pt", map_location="cpu", weights_only=False)
                m = MODEL_REGISTRY[n]()
                m.load_state_dict(ckpt["state_dict"])
                m.eval()
                self.runners[n] = (m.model_type, m)
                if isinstance(m, DeepSVDD_VAE_OOD):
                    self.ood_threshold = float(m.ood_threshold.item())
                    self.svdd_runner = m
            svdd_pt = MODEL_DIR / "Presence_v3__DeepSVDD_VAE_OOD.pt"
            if self.svdd_runner is None and svdd_pt.exists():
                ckpt = torch.load(svdd_pt, map_location="cpu", weights_only=False)
                m = DeepSVDD_VAE_OOD()
                m.load_state_dict(ckpt["state_dict"])
                m.eval()
                self.ood_threshold = float(m.ood_threshold.item())
                self.svdd_runner = m

    @property
    def display_name(self) -> str:
        tag = "5-DL Ensemble" if self.arch == "ensemble" else self.arch
        return f"Presence v3 DL ({tag} · {self.backend.upper()})"

    def predict_packets(self, packets: list[tuple[int, bytes | str, float | int]]) -> dict:
        tensors = packets_to_window_tensors(packets)
        xs = tensors["x_seq"][None, ...]
        dt = tensors["dt_rel"][None, ...]
        ms = tensors["mask"][None, ...]
        xg = tensors["x_grid"][None, ...]

        per_model_probs: dict[str, float] = {}
        ood_score: float | None = None

        if self.backend == "onnx":
            for n, (mtype, sess) in self.runners.items():
                in_set = {inp.name for inp in sess.get_inputs()}
                if mtype == "seq":
                    feed = {k: v for k, v in {"x_seq": xs, "dt_rel": dt, "mask": ms}.items() if k in in_set}
                    logits = sess.run(["logits"], feed)[0]
                elif n == "DeepSVDD_VAE_OOD":
                    logits, ood_arr = sess.run(["logits", "ood_score"], {"x_grid": xg})
                    ood_score = float(ood_arr[0])
                else:
                    logits = sess.run(["logits"], {"x_grid": xg})[0]
                per_model_probs[n] = _softmax_prob_occupied(logits)
            if ood_score is None and self.svdd_runner is not None:
                _, ood_arr = self.svdd_runner.run(["logits", "ood_score"], {"x_grid": xg})
                ood_score = float(ood_arr[0])
        else:
            with torch.no_grad():
                txs, tdt, tms, txg = (
                    torch.from_numpy(xs),
                    torch.from_numpy(dt),
                    torch.from_numpy(ms),
                    torch.from_numpy(xg),
                )
                for n, (mtype, mod) in self.runners.items():
                    if mtype == "seq":
                        logits = mod(txs, tdt, tms).numpy()
                    elif isinstance(mod, DeepSVDD_VAE_OOD):
                        det = mod.forward_details(txg)
                        logits = det["logits"].numpy()
                        ood_score = float(det["ood_score"].item())
                    else:
                        logits = mod(txg).numpy()
                    per_model_probs[n] = _softmax_prob_occupied(logits)
                if ood_score is None and isinstance(self.svdd_runner, DeepSVDD_VAE_OOD):
                    ood_score = float(self.svdd_runner.forward_details(txg)["ood_score"].item())

        p_occ = float(np.mean(list(per_model_probs.values())))
        p_emp = 1.0 - p_occ
        pred = int(p_occ >= 0.5)
        is_ood = bool(ood_score is not None and ood_score > self.ood_threshold)

        return {
            "prediction": pred,
            "label": LABELS[pred],
            "p_empty": p_emp,
            "p_occupied": p_occ,
            "confidence": max(p_emp, p_occ),
            "ood_score": ood_score,
            "ood_threshold": self.ood_threshold,
            "ood_status": "OUT OF DISTRIBUTION" if is_ood else "IN_RANGE",
            "per_model_p_occupied": per_model_probs,
            "model_name": self.display_name,
        }


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate Presence v3 Deep Learning models on a CSI session")
    p.add_argument("--arch", choices=MODEL_ORDER + ["ensemble"], default="ensemble")
    p.add_argument("--backend", choices=["onnx", "torch"], default="onnx")
    p.add_argument("--session", type=Path, required=True, help="Path to raw session directory")
    p.add_argument("--node", type=int, default=1, help="Node ID for v1 multi-node folders")
    p.add_argument("--limit-windows", type=int, default=10)
    args = p.parse_args()

    predictor = PresenceV3Predictor(arch=args.arch, backend=args.backend)
    print(f"Loaded {predictor.display_name} (DeepSVDD OOD threshold={predictor.ood_threshold:.3f})")

    meta = json.loads((args.session / "metadata.json").read_text(encoding="utf-8-sig"))
    pkts_by_window: dict[int, list[tuple[int, str, int]]] = {}

    if (args.session / "packets.jsonl").exists():
        left = int(meta["interval"]["start_ns"])
        right = int(meta["interval"]["end_ns"])
        target = meta.get("target")
        true_label = meta.get("label")
        with (args.session / "packets.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                t = int(r["host_rx_monotonic_ns"])
                if left <= t < right and r.get("packet_type") == "csi" and r.get("node_id") == 1 and r.get("csi_len_bytes") == 384:
                    w = (t - left) // 3_000_000_000
                    pkts_by_window.setdefault(int(w), []).append((t, r["datagram_b64"], int(r.get("rssi_dbm", -30))))
    else:
        run_id = meta["runs"][0]["receiver_run_id"]
        pilot = meta["presence_pilot"]
        left = int(pilot["interval"]["start_pi_ns"])
        right = int(pilot["interval"]["end_pi_ns"])
        target = pilot.get("label_value")
        true_label = pilot.get("label_name")
        with (args.session / f"node_{args.node:02d}.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("receiver_run_id") != run_id or r.get("packet_type") != "csi":
                    continue
                if r.get("csi_len_bytes") != 384:
                    continue
                t = int(r["host_rx_monotonic_ns"])
                if left <= t < right:
                    w = (t - left) // 3_000_000_000
                    pkts_by_window.setdefault(int(w), []).append((t, r["datagram_b64"], int(r.get("rssi_dbm", -30))))

    print(f"\nEvaluating session: {args.session.name} (True label: {true_label})")
    print("Window |  Sec | Result           |  Conf  | P(Occ) | OOD Score | OOD Status")
    print("-" * 80)
    total, correct, ood_cnt = 0, 0, 0
    for w in sorted(pkts_by_window.keys()):
        pkts = pkts_by_window[w]
        if len(pkts) < 20:
            continue
        res = predictor.predict_packets(pkts)
        total += 1
        if target is not None and res["prediction"] == int(target):
            correct += 1
        if res["ood_status"] != "IN_RANGE":
            ood_cnt += 1
        if total <= args.limit_windows or total % 30 == 0:
            ood_str = f"{res['ood_score']:.2f}" if res["ood_score"] is not None else "n/a"
            print(
                f"{w:6d} | {w*3:4d}s | {res['label']:16s} | {res['confidence']:6.2%} "
                f"| {res['p_occupied']:6.3f} | {ood_str:9s} | {res['ood_status']}"
            )
    print("-" * 80)
    if target is not None and total > 0:
        print(f"Session Accuracy: {correct}/{total} = {correct/total:.2%} | OOD Flagged: {ood_cnt}/{total}")
    else:
        print(f"Evaluated {total} unlabeled windows | OOD Flagged: {ood_cnt}/{total}")


if __name__ == "__main__":
    main()
