"""CLI inference tool for Presence Detection v2.
Supports inspecting a session directory, window JSON, or live array.
"""
from __future__ import annotations
import argparse
import base64
import json
import sys
from pathlib import Path
if sys.stdout:
    sys.stdout.reconfigure(encoding="utf-8")
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "presence_v2"
DEFAULT_MODEL = MODEL_DIR / "Presence_v2__CSI_Rich__LightGBM.joblib"

def decode_csi(b64: str) -> np.ndarray:
    raw = base64.b64decode(b64)
    pairs = np.frombuffer(raw, dtype=np.int8, offset=20).astype(np.float32).reshape(-1, 2)
    return np.hypot(pairs[:, 0], pairs[:, 1])

def extract_features_from_packets(pkts: list[dict]) -> dict:
    amps = np.stack([decode_csi(p["datagram_b64"]) for p in pkts])
    times = np.array([p["host_rx_monotonic_ns"] for p in pkts], dtype=np.int64)
    rssi = np.array([p["rssi_dbm"] for p in pkts], dtype=float)
    
    diffs = np.diff(amps, axis=0)
    abs_diffs = np.abs(diffs)
    motion_energy = float(abs_diffs.mean())
    rms_diff = float(np.sqrt(np.square(diffs).mean()))
    sub_std = amps.std(axis=0, ddof=0)
    mean_sub_std = float(sub_std.mean())
    
    max_sub_std = float(np.max(sub_std))
    p90_sub_std = float(np.percentile(sub_std, 90))
    p75_sub_std = float(np.percentile(sub_std, 75))
    p25_sub_std = float(np.percentile(sub_std, 25))
    iqr_sub_std = float(p75_sub_std - p25_sub_std)
    std_of_sub_std = float(np.std(sub_std))
    
    centered = amps - amps.mean(axis=0)
    try:
        s = np.linalg.svd(centered, compute_uv=False)
        top_sv1 = float(s[0]) if len(s) > 0 else 0.0
        top_sv2 = float(s[1]) if len(s) > 1 else 0.0
        top_sv3 = float(s[2]) if len(s) > 2 else 0.0
        total_var = float((s**2).sum())
        sv_energy_ratio = float((s[:3]**2).sum() / total_var) if total_var > 0 else 0.0
    except Exception:
        top_sv1, top_sv2, top_sv3, sv_energy_ratio = 0.0, 0.0, 0.0, 0.0
        
    diff_max = float(np.max(abs_diffs))
    diff_p95 = float(np.percentile(abs_diffs, 95))
    diff_p99 = float(np.percentile(abs_diffs, 99))
    diff_skew = float(((abs_diffs - abs_diffs.mean())**3).mean() / ((abs_diffs.std() + 1e-6)**3))
    
    sub_cov = np.cov(amps, rowvar=False)
    mean_abs_sub_corr = float(np.abs(sub_cov).mean())
    
    return {
        "packet_count": len(pkts),
        "mean_rssi": float(rssi.mean()),
        "std_rssi": float(rssi.std()),
        "median_iat_ms": float(np.median(np.diff(times)) / 1e6),
        "csi_mean_amp": float(amps.mean()),
        "csi_std_amp": float(amps.std()),
        "temporal_motion_energy": motion_energy,
        "temporal_rms_difference": rms_diff,
        "mean_temporal_std": mean_sub_std,
        "max_sub_std": max_sub_std,
        "p90_sub_std": p90_sub_std,
        "std_of_sub_std": std_of_sub_std,
        "iqr_sub_std": iqr_sub_std,
        "top_sv1": top_sv1,
        "top_sv2": top_sv2,
        "top_sv3": top_sv3,
        "sv_energy_ratio": sv_energy_ratio,
        "diff_max": diff_max,
        "diff_p95": diff_p95,
        "diff_p99": diff_p99,
        "diff_skew": diff_skew,
        "mean_abs_sub_corr": mean_abs_sub_corr,
    }

def predict_window(model_bundle: dict, features: dict) -> dict:
    model = model_bundle["model"]
    cols = model_bundle["feature_columns"]
    X = pd.DataFrame([{c: features[c] for c in cols}])
    pred = int(model.predict(X)[0])
    probs = model.predict_proba(X)[0]
    p_empty = float(probs[0])
    p_occupied = float(probs[1])
    class_name = model_bundle["class_names"][pred]
    
    return {
        "prediction": pred,
        "label": class_name,
        "prob_empty": p_empty,
        "prob_occupied": p_occupied,
        "confidence": max(p_empty, p_occupied),
    }

def main():
    p = argparse.ArgumentParser(description="Predict presence using v2 models")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Model artifact path")
    p.add_argument("--session", type=Path, help="Path to session folder")
    p.add_argument("--limit-windows", type=int, default=10, help="Max windows to display from session")
    args = p.parse_args()
    
    if not args.model.exists():
        p.error(f"Model file not found: {args.model}")
        
    bundle = joblib.load(args.model)
    print(f"Loaded model: {bundle['model_name']} ({bundle['feature_set']})")
    
    if args.session:
        meta = json.loads((args.session / "metadata.json").read_text(encoding="utf-8"))
        left = meta["interval"]["start_ns"]
        right = meta["interval"]["end_ns"]
        pkts_by_window: dict[int, list[dict]] = {}
        with open(args.session / "packets.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                t = r["host_rx_monotonic_ns"]
                if not left <= t < right:
                    continue
                if r.get("packet_type") == "csi" and r.get("node_id") == 1 and r.get("csi_len_bytes") == 384:
                    w = (t - left) // 3_000_000_000
                    pkts_by_window.setdefault(w, []).append(r)
                    
        total_eval = 0
        correct = 0
        target = meta.get("target")
        print(f"\nEvaluating session: {args.session.name} (True label: {meta.get('label')})")
        print("Window | Sec | Result | Confidence | P(Occupied) | P(Empty)")
        print("-" * 65)
        for w in sorted(pkts_by_window.keys()):
            pkts = pkts_by_window[w]
            if len(pkts) < 24:
                continue
            feats = extract_features_from_packets(pkts)
            res = predict_window(bundle, feats)
            total_eval += 1
            if target is not None and res["prediction"] == target:
                correct += 1
            if total_eval <= args.limit_windows or total_eval % 30 == 0:
                print(
                    f"{w:6d} | {w*3:3d}s | {res['label']:22s} | {res['confidence']:.2%} | {res['prob_occupied']:.3f} | {res['prob_empty']:.3f}"
                )
        if target is not None and total_eval > 0:
            print("-" * 65)
            print(f"Overall Session Accuracy: {correct}/{total_eval} = {correct/total_eval:.2%}")

if __name__ == "__main__":
    main()
