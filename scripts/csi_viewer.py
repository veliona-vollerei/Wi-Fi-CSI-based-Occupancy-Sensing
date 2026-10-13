"""Read-only Wi-Fi CSI viewer. Run with Streamlit; raw files are opened only as rb/r."""
from __future__ import annotations

import base64
import binascii
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SESSIONS = {"EMPTY": "presence_empty_002", "OCCUPIED": "presence_occupied_002"}
LENGTHS = (384, 256, 128)
HEADER = 20
MAX_WINDOW = 60.0
MAX_PACKETS = 2000


def decode_datagram(encoded: str) -> tuple[bytes, int, int, int]:
    raw = base64.b64decode(encoded, validate=True)
    if len(raw) < HEADER or raw[:4] != bytes.fromhex("010011c5"):
        raise ValueError("Not a CSI datagram v1")
    length = len(raw) - HEADER
    if length not in LENGTHS:
        raise ValueError(f"Unsupported CSI payload: {length} bytes")
    signed = lambda x: x if x < 128 else x - 256
    return raw, length, signed(raw[16]), signed(raw[17])


def amplitude(encoded: str, expected_length: int) -> np.ndarray:
    raw, length, _, _ = decode_datagram(encoded)
    if length != expected_length:
        raise ValueError("Different CSI payload lengths cannot share one vector")
    # Firmware stores imag/real pairs. Float conversion BEFORE squaring avoids int8 overflow.
    pairs = np.frombuffer(raw, dtype=np.int8, offset=HEADER).astype(np.float32).reshape(-1, 2)
    return np.hypot(pairs[:, 0], pairs[:, 1])


def source_path(session: str, node: int) -> Path:
    return ROOT / "raw" / SESSIONS[session] / f"node_{node:02d}.jsonl"


def fingerprint(path: Path) -> tuple[int, int]:
    info = path.stat()
    return info.st_size, info.st_mtime_ns


@st.cache_data(max_entries=4, show_spinner="Đọc metadata packet (không lưu vector CSI)...")
def read_index(path_string: str, stamp: tuple[int, int]) -> tuple[pd.DataFrame, dict]:
    """Keep only scalar metadata and file offsets, never datagrams or CSI arrays."""
    rows = []
    counts = {"invalid": 0, "non_csi": 0, "metadata_mismatch": 0}
    with Path(path_string).open("rb") as handle:
        while True:
            offset = handle.tell()
            line = handle.readline()
            if not line:
                break
            try:
                row = json.loads(line)
                if row.get("packet_type") != "csi":
                    counts["non_csi"] += 1
                    continue
                _, length, rssi, noise = decode_datagram(row["datagram_b64"])
                timestamp = row["host_rx_monotonic_ns"]
                if not isinstance(timestamp, int) or timestamp < 0:
                    raise ValueError("Invalid monotonic timestamp")
                run = row["receiver_run_id"]
                if not isinstance(run, str) or not run:
                    raise ValueError("Missing receiver run")
                mismatch = (
                    row.get("csi_len_bytes", length) != length
                    or row.get("udp_payload_len", length + HEADER) != length + HEADER
                    or row.get("rssi_dbm", rssi) != rssi
                    or row.get("noise_floor_dbm", noise) != noise
                )
                counts["metadata_mismatch"] += int(mismatch)
                rows.append((timestamp, run, offset, length, rssi, noise))
            except (ValueError, KeyError, TypeError, binascii.Error):
                counts["invalid"] += 1
    if fingerprint(Path(path_string)) != stamp:
        raise ValueError("Raw file changed during reading. Reload after recording stops.")
    frame = pd.DataFrame(rows, columns=["ns", "run", "offset", "length", "rssi", "noise"])
    counts["backwards"] = int(sum((part.ns.diff() < 0).sum() for _, part in frame.groupby("run")))
    return frame.sort_values(["run", "ns"], kind="stable").reset_index(drop=True), counts


def metadata(path: Path) -> dict:
    with (path.parent / "metadata.json").open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def scoped(frame: pd.DataFrame, meta: dict, run: str, labeled: bool) -> tuple[pd.DataFrame, float]:
    part = frame.loc[frame.run == run].copy()
    if part.empty:
        return part.assign(t=pd.Series(dtype=float)), 0.0
    run_meta = next((r for r in meta.get("runs", []) if r["receiver_run_id"] == run), {})
    if labeled:
        interval = meta.get("presence_pilot", {}).get("interval", {})
        start, end = interval.get("start_pi_ns"), interval.get("end_pi_ns")
        # Pilot intervals are a single-run clock. Never apply them across unrelated runs.
        if start is None or end is None or len(meta.get("runs", [])) != 1:
            raise ValueError("Không có khoảng nhãn đơn run đáng tin cậy; bỏ chọn chỉ vùng có nhãn.")
        part = part.loc[(part.ns >= start) & (part.ns < end)].copy()
    else:
        start = run_meta.get("start", {}).get("host_rx_monotonic_ns", int(part.ns.min()))
        end = run_meta.get("end", {}).get("host_rx_monotonic_ns", int(part.ns.max()) + 1)
    if end <= start:
        raise ValueError("Invalid run time interval")
    part["t"] = (part.ns - start) / 1e9
    return part, (end - start) / 1e9


def time_summary(frame: pd.DataFrame, duration: float, bin_seconds: float) -> pd.DataFrame:
    edges = np.arange(0.0, duration, bin_seconds)
    edges = np.append(edges, duration)
    if len(edges) < 2:
        return pd.DataFrame()
    bins = pd.cut(frame.t, edges, right=False, labels=False)
    means = frame.groupby(bins)[["rssi", "noise"]].mean().reindex(range(len(edges) - 1))
    counts = np.histogram(frame.t, bins=edges)[0]
    return pd.DataFrame({
        "time_s": edges[:-1],
        "packets/s": counts / np.diff(edges),
        "RSSI (dBm)": means.rssi.to_numpy(),
        "noise floor (dBm)": means.noise.to_numpy(),
    }).set_index("time_s")


def window_amplitudes(path: Path, frame: pd.DataFrame, length: int,
                      start: float, seconds: float, cap: int) -> tuple[np.ndarray, np.ndarray, int]:
    if length not in LENGTHS or not 0 < seconds <= MAX_WINDOW or not 1 <= cap <= MAX_PACKETS:
        raise ValueError("Invalid payload/window/packet limit")
    selected = frame.loc[(frame.length == length) & (frame.t >= start) & (frame.t < start + seconds)]
    total = len(selected)
    if total > cap:
        selected = selected.iloc[np.linspace(0, total - 1, cap, dtype=int)]
    values, times = [], []
    with path.open("rb") as handle:
        for row in selected.itertuples():
            handle.seek(int(row.offset))
            record = json.loads(handle.readline())
            if record["host_rx_monotonic_ns"] != row.ns:
                raise ValueError("Raw file changed; reload viewer")
            values.append(amplitude(record["datagram_b64"], length))
            times.append(row.t)
    matrix = np.stack(values) if values else np.empty((0, length // 2), dtype=np.float32)
    return np.asarray(times), matrix, total


def iat_ms(frame: pd.DataFrame) -> np.ndarray:
    # frame contains exactly one run; length filtering happens after this calculation.
    return np.diff(frame.ns.to_numpy(dtype=np.int64)) / 1e6


def histogram_chart(values: np.ndarray) -> None:
    if not len(values):
        st.info("Cần ít nhất hai packet để tính IAT.")
        return
    counts, edges = np.histogram(values, bins=50)
    fig, ax = plt.subplots(figsize=(10, 2.8))
    ax.stairs(counts, edges, fill=True)
    ax.set(xlabel="IAT (ms)", ylabel="Số khoảng", title="Phân bố IAT — mọi độ dài payload")
    ax.grid(alpha=0.2)
    st.pyplot(fig)
    plt.close(fig)


def profile_chart(matrix: np.ndarray, times: np.ndarray, length: int) -> None:
    if not len(matrix):
        st.info(f"Không có payload {length} byte trong cửa sổ này. Hãy đổi cửa sổ hoặc payload.")
        return
    st.caption(f"Vector có {length // 2} cặp CSI; chỉ số cặp theo thứ tự firmware, không gán tần số subcarrier.")
    fig, ax = plt.subplots(figsize=(12, 4))
    # Each column is a sampled packet, with its true (potentially irregular) timestamp.
    if len(times) > 1:
        mids = (times[:-1] + times[1:]) / 2
        xedges = np.r_[times[0] - (times[1] - times[0]) / 2,
                       mids, times[-1] + (times[-1] - times[-2]) / 2]
    else:
        xedges = np.array([times[0] - 0.0005, times[0] + 0.0005])
    mesh = ax.pcolormesh(xedges, np.arange(matrix.shape[1] + 1) - 0.5,
                         matrix.T, shading="flat", cmap="viridis", rasterized=True)
    ax.set(xlabel="Thời gian tương đối (s)", ylabel="Chỉ số cặp CSI", title="CSI amplitude heatmap")
    fig.colorbar(mesh, ax=ax, label="Amplitude (đơn vị raw)")
    st.pyplot(fig)
    plt.close(fig)
    packet = st.slider("Packet để xem profile", 0, max(1, len(matrix) - 1), 0)
    packet = min(packet, len(matrix) - 1)
    profile = pd.DataFrame({"Mean": matrix.mean(axis=0), "P10": np.percentile(matrix, 10, axis=0),
                            "P90": np.percentile(matrix, 90, axis=0),
                            f"Packet t={times[packet]:.3f}s": matrix[packet]})
    profile.index.name = "Chỉ số cặp CSI"
    st.line_chart(profile)



FEATURES = [
    "packet_count", "mean_rssi", "std_rssi", "median_iat_ms",
    "csi_mean_amplitude", "csi_std_amplitude", "temporal_motion_energy",
    "temporal_rms_difference", "mean_temporal_std",
]
LABEL_COLORS = {"EMPTY": "#55baff", "OCCUPIED": "#ffad66"}


def window_features(matrix: np.ndarray, timestamps: np.ndarray,
                    rssi: np.ndarray) -> tuple[dict, np.ndarray]:
    """All statistics use only the selected 384-byte packets in one window."""
    n = len(matrix)
    if matrix.shape != (n, 192) or len(timestamps) != n or len(rssi) != n:
        raise ValueError("Feature analysis requires 192 CSI pairs and aligned packet metadata")
    result = {name: np.nan for name in FEATURES}
    result["packet_count"] = n
    pair_std = np.full(192, np.nan)
    if n:
        values = matrix.astype(np.float64)
        result.update(mean_rssi=float(np.mean(rssi)), std_rssi=float(np.std(rssi, ddof=0)),
                      csi_mean_amplitude=float(values.mean()),
                      csi_std_amplitude=float(values.std(ddof=0)))
    if n >= 2:
        gaps = np.diff(timestamps.astype(np.int64))
        if (gaps < 0).any():
            raise ValueError("Feature packets must be ordered by monotonic time")
        differences = np.diff(values, axis=0)
        pair_std = values.std(axis=0, ddof=0)
        result.update(median_iat_ms=float(np.median(gaps) / 1e6),
                      temporal_motion_energy=float(np.abs(differences).mean()),
                      temporal_rms_difference=float(np.sqrt(np.square(differences).mean())),
                      mean_temporal_std=float(pair_std.mean()))
    return result, pair_std


@st.cache_data(max_entries=8, show_spinner="Tính feature từng cửa sổ CSI 384 byte...")
def analyze_windows(path_string: str, stamp: tuple[int, int],
                    meta_stamp: tuple[int, int], window_seconds: float = 3.0):
    """Read at most one window of amplitude at a time; cache only derived summaries in RAM."""
    path = Path(path_string)
    meta = metadata(path)
    pilot = meta.get("presence_pilot", {})
    interval = pilot.get("interval", {})
    start, end = interval.get("start_pi_ns"), interval.get("end_pi_ns")
    runs = meta.get("runs", [])
    if (not isinstance(start, int) or not isinstance(end, int)
            or end - start != 1800_000_000_000 or len(runs) != 1):
        raise ValueError("Feature analysis cần một receiver run và labeled interval đúng 1800 s")
    width = round(window_seconds * 1e9)
    if width <= 0 or width > 60_000_000_000 or (end - start) % width:
        raise ValueError("Window phải chia hết 1800 s, dài tối đa 60 s")
    frame, diagnostics = read_index(path_string, stamp)
    frame = frame.loc[(frame.run == runs[0]["receiver_run_id"])
                      & (frame.ns >= start) & (frame.ns < end) & (frame.length == 384)].copy()
    frame["window_id"] = ((frame.ns - start) // width).astype(int)
    groups = iter(frame.groupby("window_id", sort=True))
    current = next(groups, None)
    rows, pair_sum, pair_valid = [], np.zeros(192, dtype=np.float64), 0
    with path.open("rb") as handle:
        for window_id in range((end - start) // width):
            amplitudes, timestamps, rssis = [], [], []
            if current is not None and current[0] == window_id:
                for packet in current[1].itertuples():
                    handle.seek(int(packet.offset))
                    record = json.loads(handle.readline())
                    if (record["host_rx_monotonic_ns"] != packet.ns
                            or record["receiver_run_id"] != packet.run):
                        raise ValueError("Raw changed during feature analysis; reload")
                    amplitudes.append(amplitude(record["datagram_b64"], 384))
                    timestamps.append(packet.ns)
                    rssis.append(packet.rssi)
                current = next(groups, None)
            matrix = np.stack(amplitudes) if amplitudes else np.empty((0, 192))
            result, pair_std = window_features(matrix, np.asarray(timestamps, dtype=np.int64),
                                              np.asarray(rssis, dtype=np.float64))
            result.update(window_id=window_id, start_s=window_id * window_seconds,
                          end_s=(window_id + 1) * window_seconds)
            rows.append(result)
            if len(matrix) >= 2:
                pair_sum += pair_std
                pair_valid += 1
    if fingerprint(path) != stamp or fingerprint(path.parent / "metadata.json") != meta_stamp:
        raise ValueError("Raw/metadata changed during feature analysis; reload")
    pair_mean = pair_sum / pair_valid if pair_valid else np.full(192, np.nan)
    return pd.DataFrame(rows), pair_mean, diagnostics


def feature_quantiles(data: pd.DataFrame) -> pd.DataFrame:
    records = []
    for (node, label), frame in data.groupby(["node", "label"], sort=True):
        for feature in FEATURES:
            values = frame[feature].dropna()
            q = values.quantile([0.25, 0.5, 0.75, 0.95])
            records.append({"node": node, "label": label, "feature": feature, "valid_windows": len(values),
                            "median": q.loc[0.5], "p25": q.loc[0.25],
                            "p75": q.loc[0.75], "p95": q.loc[0.95]})
    return pd.DataFrame(records)


def feature_separation(data: pd.DataFrame) -> pd.DataFrame:
    """Descriptive pairwise ordering, NOT classifier training or validation."""
    rows = []
    for node, part in data.groupby("node"):
        for feature in FEATURES:
            empty = np.sort(part.loc[part.label == "EMPTY", feature].dropna().to_numpy())
            occupied = part.loc[part.label == "OCCUPIED", feature].dropna().to_numpy()
            if not len(empty) or not len(occupied):
                continue
            left = np.searchsorted(empty, occupied, side="left")
            right = np.searchsorted(empty, occupied, side="right")
            probability = float(np.mean((left + right) / (2.0 * len(empty))))
            eq = np.quantile(empty, [0.25, 0.75])
            oq = np.quantile(occupied, [0.25, 0.75])
            disjoint = bool(oq[0] > eq[1] or eq[0] > oq[1])
            rows.append({"node": node, "feature": feature,
                         "P(occupied > empty), ties=0.5": probability,
                         "IQR disjoint": disjoint,
                         "clear_descriptive_separation": disjoint and (probability <= 0.05 or probability >= 0.95)})
    return pd.DataFrame(rows)


def feature_plots(data: pd.DataFrame, pairs: dict, nodes: list[int]) -> None:
    with plt.style.context("dark_background"):
        for feature, title in [
            ("temporal_motion_energy", "1. Distribution — motion energy"),
            ("mean_temporal_std", "2. Distribution — mean temporal STD"),
        ]:
            st.markdown(f"**{title}**")
            fig, axes = plt.subplots(1, len(nodes), figsize=(7 * len(nodes), 3.2), squeeze=False)
            for ax, node in zip(axes[0], nodes):
                part = data.loc[data.node == node]
                all_values = part[feature].dropna().to_numpy()
                edges = np.histogram_bin_edges(all_values, bins=40) if len(all_values) else np.linspace(0, 1, 41)
                for label in SESSIONS:
                    values = part.loc[part.label == label, feature].dropna().to_numpy()
                    if len(values):
                        counts = np.histogram(values, bins=edges)[0] / len(values)
                        ax.stairs(counts, edges, label=label, color=LABEL_COLORS[label], linewidth=1.8)
                ax.set(title=f"Node {node}", xlabel=feature, ylabel="Tỷ lệ cửa sổ / bin")
                ax.legend()
                ax.grid(alpha=0.15)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        st.markdown("**3. Mean temporal STD theo 192 CSI pair**")
        fig, axes = plt.subplots(1, len(nodes), figsize=(7 * len(nodes), 3.2), squeeze=False, sharey=True)
        for ax, node in zip(axes[0], nodes):
            for label in SESSIONS:
                ax.plot(np.arange(192), pairs[node, label], label=label, color=LABEL_COLORS[label], linewidth=1)
            ax.set(title=f"Node {node}", xlabel="CSI pair index (không phải tần số)", ylabel="Mean window temporal STD")
            ax.legend()
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.markdown("**4. Difference — OCCUPIED − EMPTY temporal STD**")
        fig, axes = plt.subplots(1, len(nodes), figsize=(7 * len(nodes), 3.2), squeeze=False, sharey=True)
        for ax, node in zip(axes[0], nodes):
            ax.plot(np.arange(192), pairs[node, "OCCUPIED"] - pairs[node, "EMPTY"], color="#b59aff")
            ax.axhline(0, color="white", linestyle="--", linewidth=0.7)
            ax.set(title=f"Node {node}", xlabel="CSI pair index (không phải tần số)", ylabel="Difference in mean temporal STD")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.markdown("**5. Scatter — motion energy vs temporal STD**")
        fig, axes = plt.subplots(1, len(nodes), figsize=(7 * len(nodes), 3.6), squeeze=False, sharex=True, sharey=True)
        for ax, node in zip(axes[0], nodes):
            for label in SESSIONS:
                part = data.loc[(data.node == node) & (data.label == label)]
                ax.scatter(part.temporal_motion_energy, part.mean_temporal_std,
                           label=label, c=LABEL_COLORS[label], s=12, alpha=0.45)
            ax.set(title=f"Node {node}", xlabel="temporal_motion_energy", ylabel="mean_temporal_std")
            ax.legend()
            ax.grid(alpha=0.15)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)



DRIFT_FEATURES = ["temporal_motion_energy", "mean_temporal_std", "temporal_rms_difference",
                  "csi_mean_amplitude", "mean_rssi"]


def temporal_block_analysis(data: pd.DataFrame):
    """Six fixed 300s blocks; medians use chronological 3s windows, never shuffled."""
    data = data.copy()
    for _, group in data.groupby(["node", "label"]):
        ordered = group.sort_values("start_s")
        if (len(ordered) != 600
                or not np.array_equal(ordered.start_s.to_numpy(), np.arange(0, 1800, 3))
                or not np.array_equal(ordered.end_s.to_numpy(), np.arange(3, 1803, 3))):
            raise ValueError("Temporal analysis requires exactly 600 non-overlap 3s windows per session")
    data["block"] = (data.start_s // 300).astype(int) + 1
    data = data.sort_values(["node", "label", "start_s"])
    long = data.melt(id_vars=["node", "label", "block", "start_s"],
                     value_vars=DRIFT_FEATURES, var_name="feature", value_name="value")
    blocks = long.groupby(["node", "label", "block", "feature"], sort=True).agg(
        median=("value", "median"), p25=("value", lambda x: x.quantile(.25)),
        p75=("value", lambda x: x.quantile(.75)), valid_windows=("value", "count")).reset_index()
    rows, comparisons = [], []
    for node in sorted(data.node.unique()):
        for feature in DRIFT_FEATURES:
            medians, ranges = {}, {}
            for label in SESSIONS:
                values = data.loc[(data.node == node) & (data.label == label), feature]
                medians[label] = values.median()
                b = blocks.loc[(blocks.node == node) & (blocks.label == label)
                               & (blocks.feature == feature)].set_index("block").reindex(range(1, 7))
                ranges[label] = b
            e, o = ranges["EMPTY"], ranges["OCCUPIED"]
            complete = bool(e["median"].notna().all() and o["median"].notna().all())
            erange = float(e["median"].max() - e["median"].min()) if complete else np.nan
            orange = float(o["median"].max() - o["median"].min()) if complete else np.nan
            gap = abs(medians["EMPTY"] - medians["OCCUPIED"])
            drift = max(erange, orange) if complete else np.nan
            ratio = gap / drift if drift > 0 else (np.inf if drift == 0 and gap > 0 else np.nan)
            signed = o["median"] - e["median"]
            direction = np.sign(medians["OCCUPIED"] - medians["EMPTY"])
            same = int(((np.sign(signed) == direction) & (signed != 0)).sum()) if direction else 0
            disjoint = (o.p25 > e.p75) | (e.p25 > o.p75)
            for block in range(1, 7):
                comparisons.append({"node": node, "feature": feature, "block": block,
                                    "occupied_minus_empty_median": signed.loc[block],
                                    "IQR_disjoint": bool(disjoint.loc[block])})
            rows.append({"node": node, "feature": feature,
                         "median_EMPTY": medians["EMPTY"], "median_OCCUPIED": medians["OCCUPIED"],
                         "class_gap": gap, "within_empty_range": erange,
                         "within_occupied_range": orange, "separation_to_drift_ratio": ratio,
                         "same_direction_blocks": same, "IQR_disjoint_blocks": int(disjoint.sum()),
                         "all_blocks_valid": complete,
                         "stable_across_6_blocks": bool(complete and same == 6 and disjoint.all() and ratio > 1),
                         "drift_at_least_class_gap": bool(complete and drift >= gap and drift > 0)})
    return data, blocks, pd.DataFrame(rows), pd.DataFrame(comparisons)


def temporal_drift_figure(data: pd.DataFrame, feature: str, nodes: list[int]):
    """Boxplots and raw window trends, same y-scale across nodes for each row."""
    from matplotlib.patches import Patch
    with plt.style.context("dark_background"):
        fig, axes = plt.subplots(2, len(nodes), figsize=(7 * len(nodes), 7),
                                 squeeze=False, sharey="row")
        for column, node in enumerate(nodes):
            part = data.loc[data.node == node]
            ax = axes[0, column]
            for label, shift in [("EMPTY", -.18), ("OCCUPIED", .18)]:
                groups = [part.loc[(part.label == label) & (part.block == b), feature].dropna().to_numpy()
                          for b in range(1, 7)]
                bp = ax.boxplot(groups, positions=np.arange(1, 7) + shift, widths=.30,
                                patch_artist=True, manage_ticks=False, showfliers=True,
                                medianprops={"color": "white"},
                                flierprops={"marker": ".", "markersize": 2, "alpha": .3})
                for box in bp["boxes"]:
                    box.set_facecolor(LABEL_COLORS[label])
                    box.set_alpha(.6)
            ax.set(title=f"Node {node} — {feature}", xlabel="Temporal block (300 s)",
                   ylabel=feature, xticks=np.arange(1, 7))
            ax.legend(handles=[Patch(color=LABEL_COLORS[x], label=x) for x in SESSIONS])
            ax.grid(axis="y", alpha=.15)
            ax = axes[1, column]
            for label in SESSIONS:
                frame = part.loc[part.label == label].sort_values("start_s")
                ax.plot(frame.start_s, frame[feature], label=label, color=LABEL_COLORS[label],
                        linewidth=.7, alpha=.8)
            for boundary in range(300, 1800, 300):
                ax.axvline(boundary, color="white", alpha=.25, linestyle="--", linewidth=.7)
            ax.set(xlabel="Window start second (tương đối từ đầu nhãn)", ylabel=feature,
                   xlim=(0, 1800), xticks=np.arange(0, 1801, 300))
            ax.legend()
            ax.grid(alpha=.15)
        fig.tight_layout()
    return fig


def render_temporal_drift(nodes: list[int]) -> None:
    st.subheader("9. Temporal block drift — label hay session?")
    st.caption("Cố định window=3 s, CSI=384 byte, labeled interval=1800 s. "
               "6 blocks [0,300), …, [1500,1800), mỗi block 100 cửa sổ. "
               "Giữ nguyên thứ tự thời gian; độc lập với Feature window ở phía trên.")
    frames = []
    try:
        for node in nodes:
            for label in SESSIONS:
                path = source_path(label, node)
                f, _, _ = analyze_windows(str(path), fingerprint(path),
                                          fingerprint(path.parent / "metadata.json"), 3.0)
                frames.append(f.assign(node=node, label=label))
        data, blocks, summary, comparisons = temporal_block_analysis(pd.concat(frames, ignore_index=True))
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Temporal block analysis: {exc}")
        return
    st.markdown("**Between-label separation / within-label block drift**")
    st.dataframe(summary, hide_index=True)
    st.caption("class_gap = |median của 600 windows EMPTY − median của 600 windows OCCUPIED|; "
               "within-label range = max − min của 6 block medians. "
               "Ratio = class_gap / max(hai ranges). Mẫu số=0: ∞ nếu gap>0; 0/0 là NaN. "
               "Thiếu block hợp lệ: range/ratio là NaN.")
    st.caption("Cờ ổn định mô tả: 6/6 block medians cùng hướng, 6/6 IQR không giao nhau, ratio>1. "
               "Cờ drift mạnh tương đối: range trong label ≥ class_gap. "
               "Đây là quy ước mô tả, không phải kiểm định thống kê hay accuracy.")
    for node in nodes:
        part = summary.loc[summary.node == node]
        stable = part.loc[part.stable_across_6_blocks, "feature"].tolist()
        drifting = part.loc[part.drift_at_least_class_gap, "feature"].tolist()
        st.write(f"Node {node} — ổn định theo tiêu chí trên: {', '.join(stable) or 'chưa có'}. "
                 f"Drift ≥ class gap: {', '.join(drifting) or 'không có'}.")
    st.warning("Label và session trùng nhau hoàn toàn: chỉ một session EMPTY và một session OCCUPIED. "
               "Block ổn định có thể loại bớt giả thuyết drift trong session nhưng KHÔNG loại trừ "
               "offset/điều kiện riêng của session. Hai node không phải hai lần thu độc lập.")
    for feature in DRIFT_FEATURES:
        fig = temporal_drift_figure(data, feature, nodes)
        st.pyplot(fig)
        plt.close(fig)
    st.caption("Box: p25–p75, vạch trắng: median, whiskers: 1.5×IQR; vẫn hiển thị outlier. "
               "Trend dùng mọi cửa sổ 3 s, không làm mượt. Overlay theo thời gian tương đối; "
               "EMPTY/OCCUPIED không được thu đồng thời.")
    st.markdown("**Median theo node / label / block / feature**")
    st.dataframe(blocks, hide_index=True)
    with st.expander("Chênh lệch và giao nhau IQR của từng block"):
        st.dataframe(comparisons, hide_index=True)




def render_feature_analysis(default_node: int) -> None:
    st.subheader("8. Window feature analysis")
    st.caption("Chỉ labeled interval 1800 s • chỉ CSI 384 byte / 192 pairs • cửa sổ non-overlap. "
               "Phân tích này độc lập với payload, pre-roll và cửa sổ heatmap ở phía trên.")
    mode = st.radio("Node cho feature analysis", ["Node 1", "Node 2", "Compare Node1 + Node2"],
                    index=default_node - 1, horizontal=True, key="feature_node_mode")
    seconds = st.selectbox("Feature window (seconds)", [1.0, 2.0, 3.0, 5.0, 10.0, 15.0, 30.0, 60.0],
                           index=2, key="feature_seconds")
    nodes = [1, 2] if mode == "Compare Node1 + Node2" else [int(mode[-1])]
    with st.expander("Định nghĩa feature và xử lý cửa sổ thiếu packet"):
        st.markdown(
            "- Cửa sổ [start, end), neo tại đầu nhãn; IAT chỉ giữa packet 384B trong cùng cửa sổ.\n"
            "- mean/std RSSI dùng byte 16 signed int8; mọi STD dùng ddof=0.\n"
            "- csi_mean_amplitude và csi_std_amplitude: mean/STD trên toàn ma trận packet × 192 pairs.\n"
            "- temporal_motion_energy = mean(abs(diff(amplitude, axis=time))).\n"
            "- temporal_rms_difference = sqrt(mean(diff(amplitude, axis=time)²)).\n"
            "- mean_temporal_std = mean(std(amplitude, axis=time)) trên 192 pairs.\n"
            "- Dưới 2 packet: feature temporal và IAT là NaN; cửa sổ trống vẫn được đếm.\n"
            "- Profile STD: trung bình đều theo các cửa sổ đủ ≥2 packet, không trọng số packet.\n"
            "- Giữ nguyên zero pairs và giá trị raw. Pair index không phải tần số subcarrier thực.\n"
            "- Tính trong RAM từng cửa sổ; không lưu dataset đã xử lý, không split, không train."
        )
    frames, pairs, counts = [], {}, []
    try:
        for node in nodes:
            for label in SESSIONS:
                path = source_path(label, node)
                features, pair_mean, diag = analyze_windows(
                    str(path), fingerprint(path), fingerprint(path.parent / "metadata.json"), seconds)
                features = features.assign(node=node, label=label)
                frames.append(features)
                pairs[node, label] = pair_mean
                counts.append({"node": node, "label": label, "total_windows": len(features),
                               "windows_with_packets": int((features.packet_count > 0).sum()),
                               "temporal_valid_windows": int((features.packet_count >= 2).sum()),
                               "empty_windows": int((features.packet_count == 0).sum()),
                               "single_packet_windows": int((features.packet_count == 1).sum()),
                               "384B_packets": int(features.packet_count.sum())})
                if diag["invalid"] or diag["metadata_mismatch"] or diag["backwards"]:
                    st.warning(f"Node {node} {label}: kiểm tra raw {diag}; feature chỉ dùng packet hợp lệ, sắp theo monotonic.")
        data = pd.concat(frames, ignore_index=True)
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Feature analysis: {exc}")
        return
    st.markdown("**Số cửa sổ mỗi node / label**")
    st.dataframe(pd.DataFrame(counts), hide_index=True)
    feature_plots(data, pairs, nodes)
    st.markdown("**Median / p25 / p75 / p95 của từng feature**")
    st.dataframe(feature_quantiles(data), hide_index=True)
    with st.expander("Mức tách biệt mô tả trên các session hiện tại", expanded=True):
        st.caption("P là tỷ lệ so sánh mọi cặp giá trị OCCUPIED/EMPTY (hòa tính 0.5). "
                   "Gần 0: OCCUPIED thấp hơn; gần 1: cao hơn; gần 0.5: thứ hạng đan xen. "
                   "Cờ rõ = hai IQR không giao nhau và P ≤0.05 hoặc ≥0.95. "
                   "Đây là tiêu chí mô tả, không phải accuracy hoặc kiểm định khả năng tổng quát.")
        st.dataframe(feature_separation(data), hide_index=True)
        st.caption("Các cửa sổ liền nhau có thể phụ thuộc theo thời gian. Chỉ có một session mỗi label; "
                   "khác biệt có thể gắn với session/điều kiện thu, chưa chứng minh do hiện diện.")
    with st.expander("Feature của từng cửa sổ"):
        st.dataframe(data, hide_index=True)
    render_temporal_drift(nodes)




def main() -> None:
    st.set_page_config(page_title="Wi-Fi CSI Viewer", layout="wide")
    st.title("Wi-Fi CSI • EMPTY / OCCUPIED")
    st.caption("Chỉ đọc raw • không preprocess • không train • header v1: 20 byte")
    session = st.sidebar.selectbox("Session", list(SESSIONS))
    node = st.sidebar.selectbox("Node", [1, 2])
    labeled = st.sidebar.checkbox("Chỉ vùng có nhãn (bỏ pre-roll)", value=True)
    length = st.sidebar.selectbox("Độ dài CSI payload (byte)", LENGTHS)
    st.sidebar.caption("384 byte được ưu tiên. UDP datagram = CSI payload + header 20 byte.")
    bin_seconds = st.sidebar.selectbox("Độ rộng bin packet rate (s)", [1.0, 5.0, 10.0], index=1)
    if st.sidebar.button("Đọc lại dữ liệu"):
        read_index.clear()
        analyze_windows.clear()
    path = source_path(session, node)
    try:
        index, diagnostics = read_index(str(path), fingerprint(path))
        meta = metadata(path)
        runs = index.run.unique().tolist()
        if not runs:
            st.warning("Không có packet CSI v1 hợp lệ.")
            return
        run = st.sidebar.selectbox("Receiver run", runs)
        frame, duration = scoped(index, meta, run, labeled)
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Không đọc được dataset: {exc}")
        return
    st.caption(f"Nguồn: {path}")
    if frame.empty:
        st.warning("Không có packet trong phạm vi đã chọn.")
        return
    st.caption("t=0 là đầu khoảng nhãn hoặc đầu receiver run. IAT dùng host_rx_monotonic_ns, "
               "không dùng UTC và không nối qua các receiver run.")
    columns = st.columns(4)
    for col, name, value in zip(columns, ["Packet hợp lệ", "Thời lượng (s)", "Packet/s", "CSI 384 byte"],
                                [len(frame), round(duration, 3), round(len(frame) / duration, 3),
                                 int((frame.length == 384).sum())]):
        col.metric(name, value)
    with st.expander("Kiểm tra dữ liệu nguồn"):
        st.json(diagnostics)
        st.caption("invalid: dòng lỗi/không đúng CSI v1; metadata_mismatch: khác metadata JSON, "
                   "viewer dùng byte datagram; backwards: timestamp lùi trong cùng run.")
    summary = time_summary(frame, duration, bin_seconds)
    st.subheader("1. Packet rate theo thời gian")
    st.line_chart(summary[["packets/s"]])
    st.subheader("2. RSSI và noise floor")
    st.caption("Giá trị signed int8 từ byte 16/17; biểu đồ là trung bình theo bin.")
    st.line_chart(summary[["RSSI (dBm)", "noise floor (dBm)"]])
    st.subheader("3. IAT / gap distribution")
    gaps = iat_ms(frame)
    histogram_chart(gaps)
    threshold = st.number_input("Ngưỡng gap (ms)", min_value=0.0, value=200.0, step=10.0)
    if len(gaps):
        st.write({"IAT median (ms)": float(np.median(gaps)), "IAT p95 (ms)": float(np.percentile(gaps, 95)),
                  "IAT max (ms)": float(gaps.max()), "Số gap > ngưỡng": int((gaps > threshold).sum())})
    st.caption("Gap là khoảng cách giữa hai lần nhận liên tiếp, không phải kết luận mất UDP packet.")
    st.subheader("4. Payload length")
    counts = frame.length.value_counts().reindex([128, 256, 384], fill_value=0)
    st.bar_chart(pd.DataFrame({"Packet": counts.to_numpy()}, index=["128", "256", "384"]))
    st.subheader("5–6. CSI amplitude heatmap và profile")
    st.caption("Amplitude = hypot(int8[2k], int8[2k+1]) từ datagram_b64[20:]. "
               "Giữ nguyên các cặp zero/prefix firmware. Không chuẩn hóa hoặc nối các độ dài payload.")
    with st.form("csi_window"):
        start = st.number_input("Bắt đầu (giây tương đối)", min_value=0.0,
                                max_value=max(0.0, duration - 0.001), value=0.0, step=1.0)
        seconds = st.number_input("Độ dài cửa sổ (s)", min_value=0.1, max_value=MAX_WINDOW, value=10.0)
        cap = st.number_input("Tối đa packet / session", min_value=1, max_value=MAX_PACKETS, value=1000, step=100)
        compare = st.checkbox("So sánh EMPTY vs OCCUPIED", value=True)
        st.form_submit_button("Hiển thị cửa sổ")
    try:
        times, matrix, total = window_amplitudes(path, frame, length, start, seconds, int(cap))
        st.caption(f"Cửa sổ [{start:.3f}, {min(start + seconds, duration):.3f}) s: "
                   f"{total} packet phù hợp; hiển thị {len(matrix)}. "
                   "Nếu vượt giới hạn, lấy mẫu đều theo thứ tự packet trên toàn cửa sổ.")
        profile_chart(matrix, times, length)
        if compare:
            st.subheader("7. EMPTY vs OCCUPIED")
            st.caption("Cùng node, độ dài CSI và cửa sổ thời gian tương đối. "
                       "Thống kê cửa sổ dùng mọi packet; profile chỉ dùng mẫu giới hạn.")
            rows, profiles = [], {}
            for label in SESSIONS:
                other_path = source_path(label, node)
                other, _ = read_index(str(other_path), fingerprint(other_path))
                other_meta = metadata(other_path)
                other_runs = other.run.unique().tolist()
                if not other_runs:
                    st.warning(f"{label}: không có CSI hợp lệ.")
                    continue
                other_run = run if label == session else st.selectbox(f"Run so sánh {label}", other_runs)
                part, other_duration = scoped(other, other_meta, other_run, labeled)
                stop = min(start + seconds, other_duration)
                if stop <= start:
                    st.warning(f"{label}: cửa sổ nằm ngoài session.")
                    continue
                window = part.loc[(part.t >= start) & (part.t < stop)]
                selected = window.loc[window.length == length]
                dt = iat_ms(window)
                _, values, matched = window_amplitudes(other_path, part, length, start, seconds, int(cap))
                rows.append({"Session": label, "Window s": stop - start, "All packets": len(window),
                             "All packets/s": len(window) / (stop - start),
                             f"{length}B packets": matched, "CSI packets/s": matched / (stop - start),
                             "CSI RSSI dBm": selected.rssi.mean(), "CSI noise dBm": selected.noise.mean(),
                             "All IAT median ms": float(np.median(dt)) if len(dt) else np.nan,
                             "Profile samples": len(values)})
                if len(values):
                    profiles[label] = values.mean(axis=0)
                else:
                    st.warning(f"{label}: không có CSI {length} byte trong cửa sổ.")
            if rows:
                st.dataframe(pd.DataFrame(rows).set_index("Session"))
            if profiles:
                st.line_chart(pd.DataFrame(profiles).rename_axis("Chỉ số cặp CSI"))
            st.caption("So sánh mô tả tín hiệu; không suy ra độ chính xác phát hiện hiện diện.")
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Không đọc được cửa sổ CSI: {exc}")


    render_feature_analysis(node)


if __name__ == "__main__":
    main()


