"""Collect new labeled raw CSI sessions using native Windows 10 Hz ICMP scheduler and dynamic IP config."""
from __future__ import annotations

import argparse
import base64
import collections
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import socket
import threading
import time
import uuid

from network_utils import WindowsIcmpPinger, is_valid_ipv4, load_network_config
from udp_receiver_test import inspect

ROOT = Path(__file__).resolve().parents[1]
now_ns = time.perf_counter_ns


def record(data, addr, stamp, utc, run):
    row = dict(
        schema_version=1,
        session_id=run,
        receiver_run_id=run,
        host_rx_monotonic_ns=stamp,
        host_rx_utc_ns=utc,
        udp_src_ip=addr[0],
        udp_src_port=addr[1],
        udp_payload_len=len(data),
        datagram_b64=base64.b64encode(data).decode("ascii"),
        validation_errors=[],
    )
    try:
        item = inspect(data)
        row["packet_type"] = item["kind"]
        if item["kind"] == "csi":
            row.update(
                node_id=item["node"],
                csi_len_bytes=item["length"],
                sequence=item["sequence"],
                rssi_dbm=item["rssi"],
                noise_floor_dbm=item["noise"],
                freq_mhz=item["frequency_mhz"],
                csi_encoding="int8_imag_real",
            )
    except ValueError as e:
        row.update(packet_type="malformed", validation_errors=[str(e)])
    return row


def main():
    cfg = load_network_config()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--label", choices=["UNKNOWN", "EMPTY", "OCCUPIED"], default="UNKNOWN")
    p.add_argument("--confirm-label", choices=["EMPTY", "OCCUPIED"])
    p.add_argument("--activity", default="unspecified")
    p.add_argument("--seconds", type=int, default=300)
    p.add_argument("--pre-roll", type=int, default=120)
    p.add_argument("--notes", default="")
    p.add_argument("--target", default=cfg["esp32_ip"], help="ESP32-S3 IP or 'auto' (defaults to network_config.json)")
    p.add_argument("--port", type=int, default=cfg["udp_port"], help="UDP port (default: 5005)")
    args = p.parse_args()

    if args.seconds < 3 or args.seconds % 3 or args.pre_roll < 0:
        p.error("Use whole 3-second windows")
    if args.label != "UNKNOWN" and args.confirm_label != args.label:
        p.error("Operator confirmation required; otherwise use UNKNOWN")

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
    sock.bind(("0.0.0.0", args.port))
    sock.settimeout(0.2)

    run = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + args.label.lower() + "_" + uuid.uuid4().hex[:6]
    out = ROOT / "raw" / "additional_sessions" / run
    out.mkdir(parents=True, exist_ok=False)

    start = now_ns() + 1_000_000_000
    left = start + args.pre_roll * 1_000_000_000
    right = left + args.seconds * 1_000_000_000
    stop = threading.Event()
    results = []
    errors = []
    counts = collections.Counter()
    seen = set()
    previous = None
    windows = [0] * (args.seconds // 3)
    target_lock = threading.Lock()
    active_target = args.target.strip() if is_valid_ipv4(args.target) else None
    rate_hz = max(1, int(cfg["ping_hz"] or 10))

    metadata = dict(
        schema_version=1,
        session_id=run,
        label=args.label,
        target=None if args.label == "UNKNOWN" else int(args.label == "OCCUPIED"),
        operator_confirmed=args.label != "UNKNOWN",
        activity=args.activity,
        notes=args.notes,
        source_ip=active_target or "auto",
        laptop_ip=cfg["resolved_laptop_ip"],
        udp_port=args.port,
        node_id=1,
        requested_rate=rate_hz,
        protocol="ICMP Echo 32 bytes / Windows iphlpapi",
        window_seconds=3,
        feature_payload_bytes=384,
        pre_roll_seconds=args.pre_roll,
        interval=dict(start_ns=left, end_ns=right),
        clock="time.perf_counter_ns",
        completed=False,
        filter_applied_to_raw=False,
        source_sha256={
            str(q): hashlib.sha256(q.read_bytes()).hexdigest()
            for q in [ROOT / "scripts/network_utils.py", ROOT / "scripts/csi_viewer.py", Path(__file__)]
        },
    )

    def generate():
        period_ns = 1_000_000_000 // rate_hz
        try:
            with (out / "traffic.jsonl").open("w", encoding="utf-8") as tlog, WindowsIcmpPinger(timeout_ms=200) as pinger:
                next_ns = start
                while now_ns() < right and not stop.is_set():
                    wait_s = (next_ns - now_ns()) / 1e9
                    if wait_s > 0:
                        stop.wait(min(wait_s, 0.1))
                        continue
                    with target_lock:
                        cur_target = active_target
                    if cur_target:
                        res = pinger.ping_once(cur_target)
                        results.append(res)
                        tlog.write(json.dumps(res, separators=(",", ":")) + "\n")
                    next_ns += period_ns
                    if next_ns < now_ns() - period_ns:
                        next_ns = now_ns()
        except Exception as e:
            errors.append(str(e))
            stop.set()

    thread = threading.Thread(target=generate, daemon=True)
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("SESSION", out, "LABEL", args.label, "PRE_ROLL", args.pre_roll, "TARGET", active_target or "auto", flush=True)
    thread.start()
    progress = start
    try:
        with (out / "packets.jsonl").open("x", encoding="utf-8") as f:
            while now_ns() < right and not stop.is_set():
                if now_ns() >= progress:
                    print("remaining_s", max(0, round((right - now_ns()) / 1e9)), "counts", dict(counts), flush=True)
                    progress += 30_000_000_000
                try:
                    data, addr = sock.recvfrom(65535)
                except socket.timeout:
                    continue
                stamp = now_ns()
                utc = time.time_ns()
                if stamp >= right:
                    break
                row = record(data, addr, stamp, utc, run)
                if row.get("packet_type") == "csi" and row.get("node_id") == 1:
                    with target_lock:
                        if active_target is None:
                            active_target = addr[0]
                            metadata["source_ip"] = active_target
                            print("AUTO-DISCOVERED ESP32-S3 IP:", active_target, flush=True)
                row["phase"] = "labeled_interval" if left <= stamp < right else "pre_roll"
                row["label"] = args.label if left <= stamp < right else "UNKNOWN"
                f.write(json.dumps(row, separators=(",", ":")) + "\n")
                if not left <= stamp < right:
                    continue
                counts["udp"] += 1
                counts[row["packet_type"]] += 1
                with target_lock:
                    expected_src = active_target
                if expected_src and addr[0] != expected_src:
                    counts["foreign_source"] += 1
                    continue
                if row.get("node_id") != 1:
                    continue
                if row.get("packet_type") != "csi":
                    continue
                counts["csi_" + str(row["csi_len_bytes"])] += 1
                if row["csi_len_bytes"] != 384:
                    continue
                windows[(stamp - left) // 3_000_000_000] += 1
                key = (row["sequence"], hashlib.sha256(data).digest())
                if key in seen:
                    counts["exact_sequence_datagram_repeat"] += 1
                seen.add(key)
                if previous is not None:
                    delta = (row["sequence"] - previous) & 0xFFFFFFFF
                    if delta == 0:
                        counts["same_sequence_adjacent"] += 1
                    elif delta > 0x80000000:
                        counts["sequence_backwards"] += 1
                previous = row["sequence"]
        metadata["completed"] = now_ns() >= right and not errors
    except KeyboardInterrupt:
        errors.append("operator_interrupted")
    finally:
        stop.set()
        thread.join(timeout=5)
        sock.close()
        if thread.is_alive():
            errors.append("generator_stop_timeout")
        metadata.update(completed=metadata["completed"] and not errors, errors=errors, actual_end_ns=now_ns())
        calls = [r for r in results if left <= r["api_call_monotonic_ns"] < right]
        metadata["summary"] = dict(
            counts=counts,
            packet_counts_384=windows,
            actual_calls=len(calls),
            replies=sum(r["reply_ok"] for r in calls),
            timeouts=sum(r["timed_out"] for r in calls),
        )
        (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print("FINISHED", out, "completed", metadata["completed"], flush=True)
    if not metadata["completed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
