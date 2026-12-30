"""Build lossless int8 I/Q packet corpus & window index across all raw CSI sessions for Presence v3 DL.

Read-only over raw/ (preserves DATASET_SHA256.json bit-for-bit). Indexes:
  - v2_node1:     464 labeled 3s windows (5 chronological blocks matching prepare_presence_v2_dataset.py)
  - v1_node1:     1,200 labeled 3s windows (60/20/20 chronological split matching train_baseline_v1.py)
  - v1_node2:     1,200 labeled 3s windows (60/20/20 chronological split, used for SSL & multi-node study)
  - ssl_preroll:  Unlabeled pre-roll windows from v1 & v2 sessions (for leak-free CSI-MAE pretraining)
  - ood_burst:    20261014T214532Z_unknown_f5231b high-rate burst session (held out for OOD evaluation)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from csi_tensor_v3 import parse_csi_384

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "raw"
OUT_DIR = ROOT / "processed" / "presence_v3_dl"
WINDOW_NS = 3_000_000_000


def _collect_buckets(
    buckets: dict[int, list[tuple[int, np.ndarray, np.ndarray, int]]],
    min_packets: int,
    meta_fn,
    iq_chunks: list[np.ndarray],
    ts_chunks: list[np.ndarray],
    rssi_chunks: list[np.ndarray],
    rows: list[dict],
    pkt_cursor: int,
) -> int:
    for w in sorted(buckets.keys()):
        pkts = buckets[w]
        if len(pkts) < min_packets:
            continue
        pkts.sort(key=lambda item: item[0])
        n = len(pkts)
        ts_arr = np.array([p[0] for p in pkts], dtype=np.int64)
        iq_arr = np.stack([np.stack([p[1], p[2]], axis=-1).astype(np.int8) for p in pkts], axis=0)  # (N, 192, 2)
        rssi_arr = np.array([p[3] for p in pkts], dtype=np.int8)

        info = meta_fn(w, n)
        info["pkt_start"] = pkt_cursor
        info["pkt_end"] = pkt_cursor + n
        info["packet_count"] = n
        rows.append(info)

        iq_chunks.append(iq_arr)
        ts_chunks.append(ts_arr)
        rssi_chunks.append(rssi_arr)
        pkt_cursor += n
    return pkt_cursor


def build_corpus() -> tuple[pd.DataFrame, Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    iq_chunks: list[np.ndarray] = []
    ts_chunks: list[np.ndarray] = []
    rssi_chunks: list[np.ndarray] = []
    rows: list[dict] = []
    cursor = 0

    # 1. Auto-discover ALL Additional / Multi-Hour Sessions under raw/additional_sessions/*
    #    - Labeled EMPTY (0) or OCCUPIED (1) -> indexed into v2_node1 (with pre-roll routed to ssl_preroll)
    #    - Unlabeled / UNKNOWN -> routed to ood_burst (if diagnostic smoke) or ssl_preroll (for CSI-MAE pretraining)
    add_root = RAW_DIR / "additional_sessions"
    if add_root.exists():
        for sess_dir in sorted(p for p in add_root.iterdir() if p.is_dir() and (p / "metadata.json").exists()):
            sess_name = sess_dir.name
            pkt_file = sess_dir / "packets.jsonl"
            if not pkt_file.exists():
                continue
            meta = json.loads((sess_dir / "metadata.json").read_text(encoding="utf-8-sig"))
            left = int(meta["interval"]["start_ns"])
            right = int(meta["interval"]["end_ns"])
            label = str(meta.get("label", "UNKNOWN")).upper()
            raw_target = meta.get("target")
            target = int(raw_target) if raw_target in (0, 1) and label in ("EMPTY", "OCCUPIED") else -1
            node_filter = int(meta.get("node_id", 1))

            main_buckets: dict[int, list] = {}
            preroll_buckets: dict[int, list] = {}
            preroll_origin: int | None = None

            with pkt_file.open("r", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    if r.get("packet_type") != "csi" or r.get("node_id") != node_filter or r.get("csi_len_bytes") != 384:
                        continue
                    t = int(r["host_rx_monotonic_ns"])
                    try:
                        im, re, rssi, _ = parse_csi_384(r["datagram_b64"])
                    except ValueError:
                        continue
                    if left <= t < right:
                        w = (t - left) // WINDOW_NS
                        main_buckets.setdefault(int(w), []).append((t, im, re, rssi))
                    elif t < left:
                        if preroll_origin is None:
                            preroll_origin = t
                        pw = (t - preroll_origin) // WINDOW_NS
                        preroll_buckets.setdefault(int(pw), []).append((t, im, re, rssi))

            if target in (0, 1):
                cursor = _collect_buckets(
                    main_buckets,
                    min_packets=24,
                    meta_fn=lambda w, n, sn=sess_name, lb=label, tg=target, nd=node_filter: dict(
                        subset="v2_node1",
                        session=sn,
                        node_id=nd,
                        window_id=w,
                        start_s=w * 3,
                        end_s=(w + 1) * 3,
                        label=lb,
                        target=tg,
                        split="cv",
                        block=-1,
                    ),
                    iq_chunks=iq_chunks,
                    ts_chunks=ts_chunks,
                    rssi_chunks=rssi_chunks,
                    rows=rows,
                    pkt_cursor=cursor,
                )
            else:
                is_diag = meta.get("activity") == "diagnostic" or "unknown_f5231b" in sess_name
                sub_tag = "ood_burst" if is_diag else "ssl_preroll"
                sp_tag = "ood" if is_diag else "ssl"
                cursor = _collect_buckets(
                    main_buckets,
                    min_packets=24,
                    meta_fn=lambda w, n, sn=sess_name, st=sub_tag, sp=sp_tag, nd=node_filter: dict(
                        subset=st,
                        session=sn,
                        node_id=nd,
                        window_id=w,
                        start_s=w * 3,
                        end_s=(w + 1) * 3,
                        label="UNKNOWN",
                        target=-1,
                        split=sp,
                        block=-1,
                    ),
                    iq_chunks=iq_chunks,
                    ts_chunks=ts_chunks,
                    rssi_chunks=rssi_chunks,
                    rows=rows,
                    pkt_cursor=cursor,
                )

            cursor = _collect_buckets(
                preroll_buckets,
                min_packets=24,
                meta_fn=lambda w, n, sn=sess_name, nd=node_filter: dict(
                    subset="ssl_preroll",
                    session=f"{sn}_preroll",
                    node_id=nd,
                    window_id=w,
                    start_s=w * 3,
                    end_s=(w + 1) * 3,
                    label="UNKNOWN",
                    target=-1,
                    split="ssl",
                    block=-1,
                ),
                iq_chunks=iq_chunks,
                ts_chunks=ts_chunks,
                rssi_chunks=rssi_chunks,
                rows=rows,
                pkt_cursor=cursor,
            )

    # 3. Baseline v1 Sessions (presence_empty_002 & presence_occupied_002, Node 1 & Node 2)
    for label, target, folder_name in (
        ("EMPTY", 0, "presence_empty_002"),
        ("OCCUPIED", 1, "presence_occupied_002"),
    ):
        sess_dir = RAW_DIR / folder_name
        meta = json.loads((sess_dir / "metadata.json").read_text(encoding="utf-8-sig"))
        run_id = meta["runs"][0]["receiver_run_id"]
        left = int(meta["presence_pilot"]["interval"]["start_pi_ns"])
        right = int(meta["presence_pilot"]["interval"]["end_pi_ns"])

        for node_id in (1, 2):
            labeled_buckets = {}
            preroll_buckets = {}
            preroll_origin = None
            jsonl_path = sess_dir / f"node_{node_id:02d}.jsonl"
            with jsonl_path.open("r", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    if r.get("receiver_run_id") != run_id or r.get("packet_type") != "csi":
                        continue
                    if r.get("csi_len_bytes") not in (None, 384):
                        continue
                    t = int(r["host_rx_monotonic_ns"])
                    try:
                        im, re, rssi, _ = parse_csi_384(r["datagram_b64"])
                    except ValueError:
                        continue
                    if left <= t < right:
                        w = int((t - left) // WINDOW_NS)
                        labeled_buckets.setdefault(w, []).append((t, im, re, rssi))
                    elif t < left:
                        if preroll_origin is None:
                            preroll_origin = t
                        pw = int((t - preroll_origin) // WINDOW_NS)
                        preroll_buckets.setdefault(pw, []).append((t, im, re, rssi))

            subset_name = f"v1_node{node_id}"
            cursor = _collect_buckets(
                labeled_buckets,
                min_packets=2,
                meta_fn=lambda w, n, sub=subset_name, fn=folder_name, nd=node_id, lb=label, tg=target: dict(
                    subset=sub,
                    session=fn,
                    node_id=nd,
                    window_id=w,
                    start_s=w * 3,
                    end_s=(w + 1) * 3,
                    label=lb,
                    target=tg,
                    split="train" if w < 360 else ("validation" if w < 480 else "test"),
                    block=min(w // 120, 4),
                ),
                iq_chunks=iq_chunks,
                ts_chunks=ts_chunks,
                rssi_chunks=rssi_chunks,
                rows=rows,
                pkt_cursor=cursor,
            )
            cursor = _collect_buckets(
                preroll_buckets,
                min_packets=20,
                meta_fn=lambda w, n, fn=folder_name, nd=node_id: dict(
                    subset="ssl_preroll",
                    session=f"{fn}_node{nd}_preroll",
                    node_id=nd,
                    window_id=w,
                    start_s=w * 3,
                    end_s=(w + 1) * 3,
                    label="UNKNOWN",
                    target=-1,
                    split="ssl",
                    block=-1,
                ),
                iq_chunks=iq_chunks,
                ts_chunks=ts_chunks,
                rssi_chunks=rssi_chunks,
                rows=rows,
                pkt_cursor=cursor,
            )

    df = pd.DataFrame(rows)
    # Match prepare_presence_v2_dataset.py 5-block qcut assignment identically (safe for any session length)
    v2_mask = df["subset"] == "v2_node1"
    if v2_mask.any():
        def _assign_5blocks(s: pd.Series) -> pd.Series:
            if len(s) >= 5 and s.nunique() >= 5:
                return pd.qcut(s, 5, labels=False)
            return pd.Series(np.arange(len(s)) % 5, index=s.index)

        df.loc[v2_mask, "block"] = (
            df.loc[v2_mask].groupby("session")["window_id"].transform(_assign_5blocks).astype(int)
        )
        df.loc[v2_mask, "split"] = np.where(df.loc[v2_mask, "block"] == 4, "holdout_test", "train_cv")

    iq_all = np.concatenate(iq_chunks, axis=0)
    ts_all = np.concatenate(ts_chunks, axis=0)
    rssi_all = np.concatenate(rssi_chunks, axis=0)

    npz_path = OUT_DIR / "csi_iq_corpus.npz"
    csv_path = OUT_DIR / "windows_index.csv"
    np.savez_compressed(npz_path, iq=iq_all, ts=ts_all, rssi=rssi_all)
    df.to_csv(csv_path, index=False)

    print("Saved corpus index:", csv_path)
    print("Saved lossless I/Q packet archive:", npz_path, f"({npz_path.stat().st_size / (1024*1024):.2f} MB)")
    print("\nWindow counts by subset & label:")
    print(df.groupby(["subset", "label", "split"]).size().to_string())
    return df, npz_path


if __name__ == "__main__":
    build_corpus()
