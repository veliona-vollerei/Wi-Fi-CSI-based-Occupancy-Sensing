"""Node 1 Realtime & Replay Inference: Presence Detection v3 Deep Learning (5-Model ONNX Ensemble)
Serves live predictions & DeepSVDD OOD diagnostics to the 3D demo via local bridge.
"""
from __future__ import annotations
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import base64
import collections
import csv
import hashlib
import json
import logging
import queue
import socket
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

logging.getLogger("streamlit").setLevel(logging.ERROR)
import csi_viewer as viewer
from csi_tensor_v3 import normalize_ht40_612_window
from udp_receiver_test import inspect

from network_utils import BackgroundPinger, load_network_config

ROOT = Path(__file__).resolve().parents[1]
now_ns = time.perf_counter_ns

WIDTH = 3_000_000_000
LABELS = {0: "KHÔNG CÓ NGƯỜI", 1: "CÓ NGƯỜI"}
BASE_FEATURES = ["temporal_motion_energy", "mean_temporal_std", "temporal_rms_difference", "csi_mean_amplitude"]
FEATURES = BASE_FEATURES

def load_assets(version="v3", dl_arch="ensemble"):
    from predict_presence_v3_dl import PresenceV3Predictor
    predictor = PresenceV3Predictor(arch=dl_arch, backend="onnx")
    return {"Presence_v3_DL": {"v3_predictor": predictor}}, pd.DataFrame()

def extract(packets):
    matrices = [viewer.amplitude(base64.b64encode(data).decode("ascii"), 384) for _, data, _ in packets]
    matrix = np.stack(matrices) if matrices else np.empty((0, 192), dtype=np.float32)
    times = np.asarray([p[0] for p in packets], dtype=np.int64)
    rssi = np.asarray([p[2] for p in packets], dtype=np.float64)
    
    # Base 4 features
    base_f = viewer.window_features(matrix, times, rssi)[0]
    
    # Rich CSI features (SVD, tails, dispersion)
    diffs = np.diff(matrix, axis=0) if len(matrix) >= 2 else np.zeros((1, 192), dtype=np.float32)
    abs_diffs = np.abs(diffs)
    sub_std = matrix.std(axis=0, ddof=0) if len(matrix) >= 2 else np.zeros(192, dtype=np.float32)
    p75 = float(np.percentile(sub_std, 75))
    p25 = float(np.percentile(sub_std, 25))
    
    centered = matrix - matrix.mean(axis=0) if len(matrix) >= 2 else np.zeros((1, 192), dtype=np.float32)
    try:
        s = np.linalg.svd(centered, compute_uv=False)
        top_sv1 = float(s[0]) if len(s) > 0 else 0.0
        top_sv2 = float(s[1]) if len(s) > 1 else 0.0
        top_sv3 = float(s[2]) if len(s) > 2 else 0.0
        tot = float((s**2).sum())
        sv_energy_ratio = float((s[:3]**2).sum() / tot) if tot > 0 else 0.0
    except Exception:
        top_sv1, top_sv2, top_sv3, sv_energy_ratio = 0.0, 0.0, 0.0, 0.0
        
    diff_max = float(np.max(abs_diffs))
    diff_p95 = float(np.percentile(abs_diffs, 95))
    diff_p99 = float(np.percentile(abs_diffs, 99))
    diff_skew = float(((abs_diffs - abs_diffs.mean())**3).mean() / ((abs_diffs.std() + 1e-6)**3))
    
    sub_cov = np.cov(matrix, rowvar=False) if len(matrix) >= 2 else np.zeros((192, 192), dtype=np.float32)
    mean_abs_sub_corr = float(np.abs(sub_cov).mean())
    
    rich_f = dict(base_f)
    rich_f.update(
        csi_mean_amp=base_f.get("csi_mean_amplitude", 14.5),
        csi_std_amp=base_f.get("csi_std_amplitude", 0.5),
        max_sub_std=float(np.max(sub_std)),
        p90_sub_std=float(np.percentile(sub_std, 90)),
        std_of_sub_std=float(np.std(sub_std)),
        iqr_sub_std=float(p75 - p25),
        top_sv1=top_sv1,
        top_sv2=top_sv2,
        top_sv3=top_sv3,
        sv_energy_ratio=sv_energy_ratio,
        diff_max=diff_max,
        diff_p95=diff_p95,
        diff_p99=diff_p99,
        diff_skew=diff_skew,
        mean_abs_sub_corr=mean_abs_sub_corr,
    )
    return rich_f

def distribution(live, train):
    rows = []
    check_cols = [c for c in BASE_FEATURES if c in train.columns]
    for f in check_cols:
        values = pd.Series([x[f] for x in live])
        lo, hi = float(train[f].min()), float(train[f].max())
        row = dict(
            feature=f,
            live_median=float(values.median()),
            live_p25=float(values.quantile(0.25)),
            live_p75=float(values.quantile(0.75)),
            train_min=lo,
            train_max=hi,
            outside_train_range_fraction=float(((values < lo) | (values > hi)).mean()),
        )
        for label in ("EMPTY", "OCCUPIED"):
            v = train.loc[train.label == label, f]
            for key, q in (("median", 0.5), ("p25", 0.25), ("p75", 0.75)):
                row[label + "_" + key] = float(v.quantile(q))
        outside_fences = []
        for label in ("EMPTY", "OCCUPIED"):
            q1, q3 = row[label + "_p25"], row[label + "_p75"]
            spread = q3 - q1
            lower, upper = q1 - 1.5 * spread, q3 + 1.5 * spread
            row[label + "_fence_low"], row[label + "_fence_high"] = lower, upper
            outside_fences.append(row["live_median"] < lower or row["live_median"] > upper)
        row["outside_both_class_fences"] = all(outside_fences)
        row["severe"] = bool(
            row["live_median"] < lo
            or row["live_median"] > hi
            or row["outside_train_range_fraction"] > 0.5
            or all(outside_fences)
        )
        rows.append(row)
    return rows

def predict(bundle, features, packets=None):
    res = bundle["v3_predictor"].predict_packets(packets)
    return dict(
        prediction=res["prediction"],
        p_empty=res["p_empty"],
        p_occupied=res["p_occupied"],
        confidence=res["confidence"],
        ood_status=res["ood_status"],
        ood_score=res["ood_score"],
        ood_threshold=res["ood_threshold"],
        dl_votes=res["per_model_p_occupied"],
        model_name=res["model_name"],
    )

class Engine:
    def __init__(self, artifacts, train):
        self.artifacts = artifacts
        self.train = train
        self.calibration = []
        self.calib_ood_scores = []
        self.adaptive_ood_threshold = None
        self.check = None
        self.history = collections.deque(maxlen=3)
        self.primary_name = list(artifacts.keys())[0]

    def window(self, packets, overflow=False):
        f = extract(packets)
        primary_bundle = self.artifacts[self.primary_name]
        is_v3 = "v3_predictor" in primary_bundle
        default_name = (
            primary_bundle["v3_predictor"].display_name if is_v3 else "Presence v2 (Legacy ML)"
        )
        row = dict(
            f,
            packet_count_384=f["packet_count"],
            packet_rate=f["packet_count"] / 3,
            prediction=None,
            p_empty=None,
            p_occupied=None,
            confidence=None,
            stable_state=None,
            feature_status="OK",
            ood_status="NOT_CHECKED",
            display_state="ĐANG THU TÍN HIỆU",
            model_outputs={},
            model_name=default_name,
        )
        if overflow or f["packet_count"] < 20 or not all(np.isfinite(f.get(x, np.nan)) for x in BASE_FEATURES):
            row["feature_status"] = "OVERFLOW" if overflow else "INSUFFICIENT_PACKETS"
            self.history.clear()
            return row

        if self.check is None:
            self.calibration.append(f)
            row["feature_status"] = "CALIBRATING"
            row["ood_status"] = "CALIBRATING"
            # Predict during calibration for instant responsiveness & room baseline OOD adaptation
            pred_res = predict(primary_bundle, f, packets=packets)
            raw_ood = pred_res.get("ood_score")
            base_thr = pred_res.get("ood_threshold") or 4.383
            if isinstance(raw_ood, (int, float)) and np.isfinite(raw_ood) and raw_ood < 12.0:
                self.calib_ood_scores.append(float(raw_ood))
            if len(self.calibration) >= 5:  # fast 15s calibration
                self.check = True if is_v3 or self.train.empty else distribution(self.calibration, self.train)
                if self.calib_ood_scores:
                    self.adaptive_ood_threshold = max(float(base_thr), float(np.max(self.calib_ood_scores)) * 1.5 + 1.5)
            self.history.clear()
            pred_res.pop("ood_status", None)
            row.update(pred_res)
            return row

        if not is_v3 and not self.train.empty:
            outside = [
                f[x] < (self.train[x].min() * 0.7) or f[x] > (self.train[x].max() * 1.4)
                for x in BASE_FEATURES
                if x in self.train.columns
            ]
            row["ood_status"] = "OUT OF DISTRIBUTION" if sum(outside) >= 3 else "IN_RANGE"
        else:
            row["ood_status"] = "IN_RANGE"

        outputs = {name: predict(a, f, packets=packets) for name, a in self.artifacts.items()}
        row["model_outputs"] = outputs
        row.update(outputs[self.primary_name])
        if is_v3 and self.adaptive_ood_threshold is not None and isinstance(row.get("ood_score"), (int, float)):
            row["ood_threshold"] = self.adaptive_ood_threshold
            row["ood_status"] = "OUT OF DISTRIBUTION" if row["ood_score"] > self.adaptive_ood_threshold else "IN_RANGE"

        if row["ood_status"] != "IN_RANGE":
            self.history.clear()
            row["display_state"] = "TÍN HIỆU NGOÀI PHÂN BỐ"
        else:
            self.history.append(row["prediction"])
            row["display_state"] = LABELS[row["prediction"]]
            if len(self.history) >= 2:
                stable_val = collections.Counter(self.history).most_common(1)[0][0]
                row["stable_state"] = LABELS[stable_val]

        return row

def main(argv=None, on_window=None, on_status=None, stop_event=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--windows", type=int, default=1200)
    p.add_argument("--pre-roll", type=int, default=0)
    p.add_argument("--operator-label", choices=["EMPTY", "OCCUPIED"], default=None)
    p.add_argument("--version", choices=["v3"], default="v3")
    p.add_argument("--dl-arch", default="ensemble", help="Presence v3 DL architecture or 'ensemble'")
    p.add_argument("--replay", action="store_true", help="Replay real dataset sessions instead of UDP network")
    p.add_argument("--esp-ip", default=None, help="ESP32-S3 IP ('auto' or IPv4; defaults to network_config.json)")
    p.add_argument("--udp-port", type=int, default=None, help="UDP port to listen on (defaults to network_config.json)")
    p.add_argument("--ping-hz", type=int, default=None, help="ICMP Echo stimulation rate in Hz (defaults to network_config.json)")
    args = p.parse_args(argv)

    artifacts, train = load_assets(version=args.version, dl_arch=args.dl_arch)
    engine = Engine(artifacts, train)
    stop = stop_event if stop_event is not None else threading.Event()
    events = queue.Queue(maxsize=10000)
    counters = collections.Counter()

    # Determine replay mode: from flag or env
    is_replay = args.replay or os.environ.get("CSI_REPLAY") == "1"

    if is_replay:
        print("REPLAY MODE: Streaming real verified CSI sessions to 3D demo", flush=True)
        # Auto-discover all labeled EMPTY / OCCUPIED sessions in raw/additional_sessions
        add_dir = ROOT / "raw" / "additional_sessions"
        empty_sess, occ_sess = [], []
        if add_dir.exists():
            for d in sorted(p for p in add_dir.iterdir() if p.is_dir() and (p / "metadata.json").exists() and (p / "packets.jsonl").exists()):
                lbl = str(json.loads((d / "metadata.json").read_text(encoding="utf-8-sig")).get("label", "")).upper()
                if lbl == "EMPTY":
                    empty_sess.append(d)
                elif lbl == "OCCUPIED":
                    occ_sess.append(d)
        sessions = empty_sess + occ_sess
        if not sessions:
            sessions = [
                ROOT / "raw" / "additional_sessions" / "20261014T220707Z_empty_76b437",
                ROOT / "raw" / "additional_sessions" / "20261014T214801Z_occupied_f4203a",
            ]
        
        def replay_worker():
            sess_idx = 0
            while not stop.is_set():
                cur_sess = sessions[sess_idx % len(sessions)]
                sess_idx += 1
                meta = json.loads((cur_sess / "metadata.json").read_text(encoding="utf-8"))
                left = meta["interval"]["start_ns"]
                right = meta["interval"]["end_ns"]
                print(f"Replaying session: {cur_sess.name} ({meta.get('label')})", flush=True)
                
                # Group 384B csi packets by 3s window
                pkts_by_w = {}
                with open(cur_sess / "packets.jsonl", "r", encoding="utf-8") as f:
                    for line in f:
                        r = json.loads(line)
                        t = r["host_rx_monotonic_ns"]
                        if left <= t < right and r.get("packet_type") == "csi" and r.get("csi_len_bytes") == 384:
                            w = (t - left) // WIDTH
                            pkts_by_w.setdefault(w, []).append(r)
                            
                for w in sorted(pkts_by_w.keys()):
                    if stop.is_set():
                        break
                    raw_pkts = pkts_by_w[w]
                    for r in raw_pkts:
                        data = base64.b64decode(r["datagram_b64"])
                        events.put((r["host_rx_monotonic_ns"], data, r.get("rssi_dbm", -30.0)))
                    if on_status:
                        on_status({"kind": "packet", "at": time.monotonic()})
                    time.sleep(3.0)  # Real-time 3s cadence
                    
        thread = threading.Thread(target=replay_worker, daemon=True)
        thread.start()

        # Run loop
        wid = 0
        while not stop.is_set() and wid < args.windows:
            packets = []
            start_t = time.monotonic()
            while time.monotonic() - start_t < 3.0 and not stop.is_set():
                try:
                    pkt = events.get(timeout=0.1)
                    packets.append(pkt)
                except queue.Empty:
                    pass
            if stop.is_set():
                break
            if len(packets) >= 20:
                row = engine.window(packets)
                row.update(
                    window_id=wid,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    operator_label=args.operator_label,
                )
                if on_window:
                    on_window(row)
                wid += 1
                conf_val = row.get("confidence")
                conf_str = f"{conf_val:.1%}" if isinstance(conf_val, (int, float)) else "—"
                print(f"Window #{wid}: {row.get('display_state')} | Conf: {conf_str} | Model: {row.get('model_name')}", flush=True)

    else:
        # LIVE UDP RECEIVE MODE (ESP32 Node 1 on configured UDP port + 10 Hz ICMP stimulator)
        net_cfg = load_network_config()
        udp_port = int(args.udp_port or net_cfg["udp_port"])
        ping_hz = net_cfg["ping_hz"] if args.ping_hz is None else int(args.ping_hz)
        if args.esp_ip:
            initial_esp_ip = None if args.esp_ip.strip().lower() == "auto" else args.esp_ip.strip()
        else:
            initial_esp_ip = net_cfg["resolved_esp32_ip"]

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
        try:
            sock.bind(("0.0.0.0", udp_port))
        except OSError as e:
            print(f"UDP {udp_port} bind error: {e}", flush=True)
            if on_status:
                on_status({"kind": "error", "state": "TRAFFIC_ERROR", "detail": str(e)})
            return
        sock.settimeout(0.2)
        pinger = BackgroundPinger(target_ip=initial_esp_ip, rate_hz=ping_hz, stop_event=stop)
        pinger.start()

        start = now_ns() + 1_000_000_000
        origin = start + args.pre_roll * 1_000_000_000

        def receive():
            while not stop.is_set():
                try:
                    data, source = sock.recvfrom(65535)
                except socket.timeout:
                    continue
                except OSError:
                    if stop.is_set():
                        break
                    continue
                stamp = now_ns()
                counters["udp"] += 1
                try:
                    item = inspect(data)
                except ValueError:
                    counters["malformed"] += 1
                    continue
                if item["kind"] != "csi" or item["length"] not in (384, 612):
                    continue
                if pinger.target_ip != source[0]:
                    if pinger.set_target(source[0]):
                        print(f"[AUTO-IP] Discovered ESP32-S3 at {source[0]} -> {ping_hz} Hz ICMP active", flush=True)
                if on_status:
                    on_status({"kind": "packet", "at": time.monotonic(), "source_ip": source[0]})
                try:
                    events.put_nowait((stamp, data, item["rssi"], item["length"]))
                except queue.Full:
                    pass

        t_rx = threading.Thread(target=receive, daemon=True)
        t_rx.start()

        print(
            f"LIVE UDP {udp_port} listening on Laptop {net_cfg['resolved_laptop_ip']} "
            f"for ESP32-S3 ({initial_esp_ip or 'auto-detect'}, ping={ping_hz}Hz)...",
            flush=True,
        )
        try:
            for wid in range(args.windows):
                left = origin + wid * WIDTH
                right = left + WIDTH
                pkts_384 = []
                pkts_612 = []
                while not stop.is_set() and now_ns() < right:
                    try:
                        ts, raw_d, rssi_v, csi_len = events.get(timeout=0.1)
                        if csi_len == 384:
                            pkts_384.append((ts, raw_d, rssi_v))
                        elif csi_len == 612:
                            pkts_612.append((ts, raw_d, rssi_v))
                    except queue.Empty:
                        pass
                if stop.is_set():
                    break
                if len(pkts_384) >= 20 or len(pkts_384) >= len(pkts_612):
                    packets = pkts_384
                    mode_tag = "HT20-384B"
                else:
                    packets = normalize_ht40_612_window(pkts_612)
                    mode_tag = "HT40-612B"
                row = engine.window(packets)
                row.update(
                    window_id=wid,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    operator_label=args.operator_label,
                )
                if on_window:
                    on_window(row)
                conf_val = row.get("confidence")
                conf_str = f"{conf_val:.1%}" if isinstance(conf_val, (int, float)) else "—"
                print(
                    f"Window #{wid + 1} ({len(packets)} pkts {mode_tag}): {row.get('display_state')} "
                    f"| Conf: {conf_str} | OOD: {row.get('ood_status')}",
                    flush=True,
                )
        finally:
            stop.set()
            t_rx.join(timeout=1.0)
            pinger.stop()
            sock.close()

if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
