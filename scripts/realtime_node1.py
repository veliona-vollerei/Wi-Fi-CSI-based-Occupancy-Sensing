"""Node 1 Realtime & Replay Inference: Presence Detection v2 (97.2% Ensemble / 96.1% LightGBM)
Serves live predictions to the 3D demo via local bridge.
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

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

logging.getLogger("streamlit").setLevel(logging.ERROR)
import csi_viewer as viewer
from udp_receiver_test import inspect

ROOT = Path(__file__).resolve().parents[1]

# Graceful traffic import
try:
    OLD = Path("C:/Users/dinht/ruview-traffic")
    sys.path.insert(0, str(OLD))
    from windows_traffic import WindowsIcmp, run_schedule
    from traffic_common import JsonLog, now_ns
    HAS_WINDOWS_TRAFFIC = True
except Exception:
    HAS_WINDOWS_TRAFFIC = False
    def now_ns():
        return time.perf_counter_ns()
    class JsonLog:
        def __init__(self, *args, **kwargs): pass
        def write(self, *args, **kwargs): pass
        def close(self): pass

WIDTH = 3_000_000_000
LABELS = {0: "KHÔNG CÓ NGƯỜI", 1: "CÓ NGƯỜI"}
BASE_FEATURES = ["temporal_motion_energy", "mean_temporal_std", "temporal_rms_difference", "csi_mean_amplitude"]
FEATURES = BASE_FEATURES

def load_assets(version="v2"):
    if version == "v2":
        # Load primary Presence v2 model
        v2_dir = ROOT / "models" / "presence_v2"
        model_file = v2_dir / "Presence_v2__CSI_Rich__Voting_Ensemble.joblib"
        if not model_file.exists():
            model_file = v2_dir / "Presence_v2__CSI_Rich__LightGBM.joblib"
        if not model_file.exists():
            model_file = next(v2_dir.glob("*.joblib"))
            
        bundle = joblib.load(model_file)
        train_csv = ROOT / "processed" / "presence_v2" / "dataset_presence_v2.csv"
        train = pd.read_csv(train_csv)
        return {"Presence_v2": bundle}, train.copy()
    else:
        # Fallback to legacy baseline_v1
        manifest = json.loads((ROOT / "models/baseline_v1/manifest.json").read_text())
        artifacts = {}
        for name in ["HistGradientBoostingClassifier", "RandomForestClassifier", "LogisticRegression"]:
            filename = f"Node1__A_CSI_only__{name}.joblib"
            a = joblib.load(ROOT / "models/baseline_v1" / filename)
            artifacts[name] = a
        train = pd.read_csv(ROOT / "processed/baseline_v1/dataset_node1.csv")
        return artifacts, train[train.split == "train"].copy()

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

def predict(bundle, features):
    if "model" in bundle and "feature_columns" in bundle:
        # Presence v2 bundle
        model = bundle["model"]
        cols = bundle["feature_columns"]
        frame = pd.DataFrame([{c: features.get(c, 0.0) for c in cols}])
        prediction = int(model.predict(frame)[0])
        probs = model.predict_proba(frame)[0]
        return dict(
            prediction=prediction,
            p_empty=float(probs[0]),
            p_occupied=float(probs[1]),
            confidence=float(max(probs)),
            model_name=bundle.get("model_name", "Presence v2"),
        )
    else:
        # Legacy pipeline
        frame = pd.DataFrame([{f: features[f] for f in bundle["feature_columns"]}])
        model = bundle["pipeline"]
        prediction = int(model.predict(frame)[0])
        probs = model.predict_proba(frame)[0]
        by_class = {int(c): float(p) for c, p in zip(model.classes_, probs)}
        return dict(
            prediction=prediction,
            p_empty=by_class[0],
            p_occupied=by_class[1],
            confidence=float(max(probs)),
            model_name="Baseline v1",
        )

class Engine:
    def __init__(self, artifacts, train):
        self.artifacts = artifacts
        self.train = train
        self.calibration = []
        self.check = None
        self.history = collections.deque(maxlen=3)
        self.primary_name = list(artifacts.keys())[0]

    def window(self, packets, overflow=False):
        f = extract(packets)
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
            model_name="Presence v2 (Voting Ensemble 97.2%)",
        )
        if overflow or f["packet_count"] < 20 or not all(np.isfinite(f.get(x, np.nan)) for x in BASE_FEATURES):
            row["feature_status"] = "OVERFLOW" if overflow else "INSUFFICIENT_PACKETS"
            self.history.clear()
            return row

        if self.check is None:
            self.calibration.append(f)
            row["feature_status"] = "CALIBRATING"
            row["ood_status"] = "CALIBRATING"
            if len(self.calibration) >= 5:  # fast 15s calibration
                self.check = distribution(self.calibration, self.train)
            self.history.clear()
            # Predict during calibration for instant responsiveness
            pred_res = predict(self.artifacts[self.primary_name], f)
            row.update(pred_res)
            return row

        # Check OOD bounds against real dataset
        outside = [
            f[x] < (self.train[x].min() * 0.7) or f[x] > (self.train[x].max() * 1.4)
            for x in BASE_FEATURES
            if x in self.train.columns
        ]
        row["ood_status"] = "OUT OF DISTRIBUTION" if sum(outside) >= 3 else "IN_RANGE"

        outputs = {name: predict(a, f) for name, a in self.artifacts.items()}
        row["model_outputs"] = outputs
        row.update(outputs[self.primary_name])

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
    p.add_argument("--version", choices=["v1", "v2"], default="v2")
    p.add_argument("--replay", action="store_true", help="Replay real dataset sessions instead of UDP network")
    args = p.parse_args(argv)

    artifacts, train = load_assets(version=args.version)
    engine = Engine(artifacts, train)
    stop = stop_event if stop_event is not None else threading.Event()
    events = queue.Queue(maxsize=10000)
    counters = collections.Counter()

    # Determine replay mode: from flag or env
    is_replay = args.replay or os.environ.get("CSI_REPLAY") == "1"

    if is_replay:
        print("REPLAY MODE: Streaming real verified CSI sessions to 3D demo", flush=True)
        # Prepare replay sessions: Empty followed by Occupied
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
                print(f"Window #{wid}: {row.get('display_state')} | Conf: {row.get('confidence', 0):.1%} | Model: {row.get('model_name')}", flush=True)

    else:
        # LIVE UDP RECEIVE MODE (ESP32 Node 1 on port 5005)
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
        try:
            sock.bind(("0.0.0.0", 5005))
        except OSError as e:
            print(f"UDP 5005 bind error: {e}", flush=True)
            if on_status:
                on_status({"kind": "error", "state": "TRAFFIC_ERROR", "detail": str(e)})
            return
        sock.settimeout(0.2)
        start = now_ns() + 1_000_000_000
        origin = start + args.pre_roll * 1_000_000_000

        def receive():
            while not stop.is_set():
                try:
                    data, source = sock.recvfrom(65535)
                except socket.timeout:
                    continue
                stamp = now_ns()
                counters["udp"] += 1
                try:
                    item = inspect(data)
                except ValueError:
                    counters["malformed"] += 1
                    continue
                if item["kind"] != "csi" or item["length"] != 384:
                    continue
                if on_status:
                    on_status({"kind": "packet", "at": time.monotonic()})
                try:
                    events.put_nowait((stamp, data, item["rssi"]))
                except queue.Full:
                    pass

        t_rx = threading.Thread(target=receive, daemon=True)
        t_rx.start()

        print(f"LIVE UDP 5005 listening for ESP32 Node 1... (Model: {engine.primary_name})", flush=True)
        try:
            for wid in range(args.windows):
                left = origin + wid * WIDTH
                right = left + WIDTH
                packets = []
                while not stop.is_set() and now_ns() < right:
                    try:
                        p_item = events.get(timeout=0.1)
                        packets.append(p_item)
                    except queue.Empty:
                        pass
                if stop.is_set():
                    break
                row = engine.window(packets)
                row.update(
                    window_id=wid,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    operator_label=args.operator_label,
                )
                if on_window:
                    on_window(row)
                print(f"Window #{wid}: {row.get('display_state')} | Conf: {row.get('confidence', 0):.1%}", flush=True)
        finally:
            sock.close()

if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
