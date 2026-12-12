"""Extract rich CSI and RF features from raw session data for presence detection v2.
Outputs processed dataset with both CSI-only and combined features.
"""
from __future__ import annotations
import base64
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_ADDITIONAL = ROOT / "raw" / "additional_sessions"
OUT_DIR = ROOT / "processed" / "presence_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def decode_csi(b64: str) -> np.ndarray:
    raw = base64.b64decode(b64)
    pairs = np.frombuffer(raw, dtype=np.int8, offset=20).astype(np.float32).reshape(-1, 2)
    return np.hypot(pairs[:, 0], pairs[:, 1])

def process_session(session_name: str) -> list[dict]:
    sess_dir = RAW_ADDITIONAL / session_name
    meta = json.loads((sess_dir / "metadata.json").read_text(encoding="utf-8"))
    left = meta["interval"]["start_ns"]
    right = meta["interval"]["end_ns"]
    label = meta["label"]
    target = meta["target"]
    
    # Bucket packets into 3-second windows
    pkts_by_window: dict[int, list[dict]] = {}
    with open(sess_dir / "packets.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            t = r["host_rx_monotonic_ns"]
            if not left <= t < right:
                continue
            if r.get("packet_type") == "csi" and r.get("node_id") == 1 and r.get("csi_len_bytes") == 384:
                w = (t - left) // 3_000_000_000
                pkts_by_window.setdefault(w, []).append(r)
                
    rows = []
    max_w = (right - left) // 3_000_000_000
    for w in range(max_w):
        pkts = pkts_by_window.get(w, [])
        if len(pkts) < 24:
            continue
        
        amps = np.stack([decode_csi(p["datagram_b64"]) for p in pkts])  # (N, 192)
        times = np.array([p["host_rx_monotonic_ns"] for p in pkts], dtype=np.int64)
        rssi = np.array([p["rssi_dbm"] for p in pkts], dtype=float)
        
        # Base differences and temporal stats
        diffs = np.diff(amps, axis=0)  # (N-1, 192)
        abs_diffs = np.abs(diffs)
        motion_energy = float(abs_diffs.mean())
        rms_diff = float(np.sqrt(np.square(diffs).mean()))
        sub_std = amps.std(axis=0, ddof=0)  # (192,)
        mean_sub_std = float(sub_std.mean())
        
        # Subcarrier-level dispersion and distribution
        max_sub_std = float(np.max(sub_std))
        p90_sub_std = float(np.percentile(sub_std, 90))
        p75_sub_std = float(np.percentile(sub_std, 75))
        p25_sub_std = float(np.percentile(sub_std, 25))
        iqr_sub_std = float(p75_sub_std - p25_sub_std)
        std_of_sub_std = float(np.std(sub_std))
        
        # SVD / PCA on subcarrier variations (captures multipath rank expansion)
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
            
        # Diff distribution tails (motion burst sensitivity)
        diff_max = float(np.max(abs_diffs))
        diff_p95 = float(np.percentile(abs_diffs, 95))
        diff_p99 = float(np.percentile(abs_diffs, 99))
        diff_skew = float(((abs_diffs - abs_diffs.mean())**3).mean() / ((abs_diffs.std() + 1e-6)**3))
        
        # Subcarrier covariance mean magnitude
        sub_cov = np.cov(amps, rowvar=False)
        mean_abs_sub_corr = float(np.abs(sub_cov).mean())
        
        row = dict(
            session=session_name,
            window_id=w,
            start_s=w * 3,
            end_s=(w + 1) * 3,
            label=label,
            target=target,
            packet_count=len(pkts),
            mean_rssi=float(rssi.mean()),
            std_rssi=float(rssi.std()),
            median_iat_ms=float(np.median(np.diff(times)) / 1e6),
            csi_mean_amp=float(amps.mean()),
            csi_std_amp=float(amps.std()),
            temporal_motion_energy=motion_energy,
            temporal_rms_difference=rms_diff,
            mean_temporal_std=mean_sub_std,
            max_sub_std=max_sub_std,
            p90_sub_std=p90_sub_std,
            std_of_sub_std=std_of_sub_std,
            iqr_sub_std=iqr_sub_std,
            top_sv1=top_sv1,
            top_sv2=top_sv2,
            top_sv3=top_sv3,
            sv_energy_ratio=sv_energy_ratio,
            diff_max=diff_max,
            diff_p95=diff_p95,
            diff_p99=diff_p99,
            diff_skew=diff_skew,
            mean_abs_sub_corr=mean_abs_sub_corr
        )
        rows.append(row)
    return rows

def main():
    sessions = [
        "20261014T214801Z_occupied_f4203a",
        "20261014T220707Z_empty_76b437"
    ]
    all_rows = []
    for s in sessions:
        rows = process_session(s)
        print(f"Processed {s}: {len(rows)} windows")
        all_rows.extend(rows)
        
    df = pd.DataFrame(all_rows)
    # Assign 5 temporal blocks per session
    df["block"] = df.groupby("session")["window_id"].transform(lambda s: pd.qcut(s, 5, labels=False))
    
    out_csv = OUT_DIR / "dataset_presence_v2.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved {len(df)} total windows to {out_csv}")

if __name__ == "__main__":
    main()
