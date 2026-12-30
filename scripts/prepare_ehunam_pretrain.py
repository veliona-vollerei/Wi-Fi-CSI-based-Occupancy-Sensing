"""Extract and align raw/EHUNAM (.mat, 32.7 GB, 1,135 captures across 7 campaigns & 4 rooms)
into a compact ESP32-aligned int8 I/Q pretraining corpus for Direction 1:
  1. Removes IEEE 802.11n/ac null, pilot & constant Nexmon header subcarriers (matching Subcarrier.m + dead-bin check)
  2. Subsamples 80 MHz burst captures onto realistic ESP32-S3 10-18 Hz packet cadence (28-46 pkts / 3s window)
  3. Interpolates complex I/Q across frequency to 192 subcarriers and aligns per-capture median gain to ESP32 scale (15.5)
  4. Routes Empty ('E') and Machine-Only ('MAR'/'MR') to target=0 (NO HUMAN), and 'HAR'/'PC' to target=1 (HUMAN PRESENT)
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
EHUNAM_DIR = ROOT / "raw" / "EHUNAM"
OUT_DIR = ROOT / "processed" / "presence_v3_dl"

# 0-based indices corresponding to EHUNAM's official Subcarrier.m (plus Nexmon bin 60 constant metadata word)
REM_20 = np.array([0, 1, 2, 3, 32, 60, 61, 62, 63], dtype=int)
REM_80A = np.r_[0:6, 127:131, 251:256].astype(int)
REM_80B = np.r_[0:6, 32, 59:70, 96, 123:134, 160, 187:198, 224, 251:256].astype(int)
TARGET_SUBCARRIERS = 192


def _interp_subcarriers_complex(csi_clean: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized linear interpolation of complex (N, S_clean) -> (imag, real) of shape (N, 192)."""
    s_in = csi_clean.shape[1]
    if s_in == TARGET_SUBCARRIERS:
        return np.imag(csi_clean).astype(np.float32), np.real(csi_clean).astype(np.float32)
    grid = np.linspace(0.0, s_in - 1, TARGET_SUBCARRIERS, dtype=np.float64)
    lo = np.clip(np.floor(grid).astype(int), 0, max(0, s_in - 2))
    hi = np.minimum(lo + 1, s_in - 1)
    w = (grid - lo)[None, :].astype(np.float32)
    re_in = np.real(csi_clean).astype(np.float32)
    im_in = np.imag(csi_clean).astype(np.float32)
    re_out = (1.0 - w) * re_in[:, lo] + w * re_in[:, hi]
    im_out = (1.0 - w) * im_in[:, lo] + w * im_in[:, hi]
    return im_out, re_out


def process_one_mat(task: tuple[str, int]) -> dict:
    path_str, file_seed = task
    p = Path(path_str)
    rng = np.random.default_rng(file_seed)

    parts = p.stem.split("_")
    campaign = "_".join(parts[:2]) if len(parts) >= 2 else parts[0]
    app_from_name = parts[3].upper() if len(parts) >= 4 else "UNKNOWN"
    act_from_name = parts[5] if len(parts) >= 6 else ""

    try:
        m = loadmat(
            p,
            simplify_cells=True,
            variable_names=["BW", "CSI", "Subcarriers", "Enviroment", "TimeStamp", "Application"],
        )
    except Exception as exc:
        return {"ok": False, "file": p.name, "reason": str(exc)}

    csi = m.get("CSI")
    ts = m.get("TimeStamp")
    if csi is None or ts is None or getattr(csi, "ndim", 0) != 2 or len(csi) < 20:
        return {"ok": False, "file": p.name, "reason": "invalid_csi_or_timestamp"}

    ts = np.asarray(ts, dtype=np.float64).ravel()
    if len(ts) != len(csi):
        n_min = min(len(ts), len(csi))
        ts, csi = ts[:n_min], csi[:n_min]

    bw = int(m.get("BW", 20))
    sub = int(m.get("Subcarriers", csi.shape[1]))
    env = str(m.get("Enviroment", "Unknown"))
    app = str(m.get("Application", app_from_name)).upper()

    # 1. Remove null, pilot, and constant hardware header subcarriers
    n_cols = csi.shape[1]
    if bw == 20 and sub != 56:
        keep = np.setdiff1d(np.arange(n_cols), REM_20[REM_20 < n_cols])
    elif bw == 80:
        rem = REM_80B if env == "Industrial Laboratory" else REM_80A
        keep = np.setdiff1d(np.arange(n_cols), rem[rem < n_cols])
    else:
        keep = np.arange(n_cols)

    clean_all = csi[:, keep]
    # Sample up to 512 rows to detect any remaining dead/constant metadata column rapidly
    probe = np.abs(clean_all[:: max(1, len(clean_all) // 512)])
    col_std = probe.std(axis=0)
    col_med = np.median(probe, axis=0)
    glob_med = max(float(np.median(col_med[col_med > 0])) if np.any(col_med > 0) else 1.0, 1.0)
    valid_cols = (col_std > 1e-4) & (col_med < 6.0 * glob_med) & (col_med > 0.02 * glob_med)
    if valid_cols.sum() >= 16:
        clean_all = clean_all[:, valid_cols]
        amp_med = float(np.median(probe[:, valid_cols]))
    else:
        amp_med = glob_med

    # Single per-capture gain factor aligning median amplitude to ESP32-S3 physical int8 scale (~15.5)
    gain = 15.5 / max(amp_med, 1e-3)

    # Determine label: E / MAR / MR (no human) -> 0; HAR / PC / PC+MAR (human present) -> 1
    if app in ("E", "MAR", "MR"):
        target = 0
        label = "EMPTY" if app == "E" else "EMPTY_MACHINE"
        max_win_take = 10  # Oversample Empty to balance 224 Empty vs 911 HAR/PC files
    elif app in ("HAR", "PC", "PC+MAR"):
        target = 1
        label = "OCCUPIED"
        max_win_take = 4 if app == "HAR" else 3
    else:
        target = -1
        label = "UNKNOWN"
        max_win_take = 3

    t0 = float(ts[0])
    rel_t = np.maximum.accumulate(ts - t0)
    duration = float(rel_t[-1])
    n_total_win = int(duration // 3.0)
    if n_total_win < 1:
        return {"ok": False, "file": p.name, "reason": "duration_lt_3s"}

    win_ids = (
        np.linspace(0, n_total_win - 1, min(n_total_win, max_win_take), dtype=int)
        if n_total_win > max_win_take
        else np.arange(n_total_win, dtype=int)
    )
    win_ids = np.unique(win_ids)

    extracted = []
    for w in win_ids:
        left_s, right_s = w * 3.0, (w + 1) * 3.0
        i0 = int(np.searchsorted(rel_t, left_s, side="left"))
        i1 = int(np.searchsorted(rel_t, right_s, side="left"))
        n_avail = i1 - i0
        if n_avail < 18:
            continue

        # Subsample high-rate 80 MHz captures onto realistic ESP32-S3 10-16 Hz cadence (28-46 pkts / 3s)
        target_pkts = int(rng.integers(28, 47))
        if n_avail > target_pkts:
            # Stratified jittered sampling across the window so inter-packet dt mimics Wi-Fi UDP jitter
            base_pos = np.linspace(0, n_avail - 1, target_pkts)
            jitter = rng.uniform(-0.35, 0.35, size=target_pkts) * (n_avail / target_pkts)
            sel = np.unique(np.clip(np.round(base_pos + jitter).astype(int), 0, n_avail - 1))
            if len(sel) < 18:
                sel = np.linspace(0, n_avail - 1, target_pkts, dtype=int)
            idx = i0 + sel
        else:
            idx = np.arange(i0, i1)

        w_csi = clean_all[idx] * gain
        im_192, re_192 = _interp_subcarriers_complex(w_csi)
        iq_int8 = np.stack(
            [
                np.clip(np.round(im_192), -127, 127).astype(np.int8),
                np.clip(np.round(re_192), -127, 127).astype(np.int8),
            ],
            axis=-1,
        )
        ts_ns = np.round((rel_t[idx] - left_s) * 1e9).astype(np.int64)
        extracted.append((int(w), iq_int8, ts_ns))

    return {
        "ok": True,
        "file": p.name,
        "campaign": campaign,
        "environment": env,
        "bw": bw,
        "app": app,
        "activity": act_from_name,
        "label": label,
        "target": target,
        "windows": extracted,
    }


def build_ehunam_corpus() -> tuple[pd.DataFrame, Path]:
    if not EHUNAM_DIR.exists():
        raise FileNotFoundError(f"EHUNAM directory not found at {EHUNAM_DIR}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mat_files = sorted(EHUNAM_DIR.rglob("*.mat"))
    print(f"Found {len(mat_files)} EHUNAM .mat files in {EHUNAM_DIR}", flush=True)

    t0 = time.perf_counter()
    tasks = [(str(p), 10000 + idx) for idx, p in enumerate(mat_files)]

    iq_chunks: list[np.ndarray] = []
    ts_chunks: list[np.ndarray] = []
    rows: list[dict] = []
    skipped: list[tuple[str, str]] = []
    cursor = 0

    with ProcessPoolExecutor(max_workers=6) as pool:
        for done_i, res in enumerate(pool.map(process_one_mat, tasks, chunksize=8), start=1):
            if not res["ok"]:
                skipped.append((res["file"], res["reason"]))
                continue
            for wid, iq_arr, ts_arr in res["windows"]:
                n = len(ts_arr)
                rows.append(
                    dict(
                        subset="ehunam_pretrain",
                        session=res["file"],
                        campaign=res["campaign"],
                        environment=res["environment"],
                        bw_mhz=res["bw"],
                        app=res["app"],
                        activity=res["activity"],
                        window_id=wid,
                        label=res["label"],
                        target=res["target"],
                        pkt_start=cursor,
                        pkt_end=cursor + n,
                        packet_count=n,
                    )
                )
                iq_chunks.append(iq_arr)
                ts_chunks.append(ts_arr)
                cursor += n
            if done_i % 200 == 0 or done_i == len(tasks):
                print(
                    f"  [{done_i:4d}/{len(tasks)}] {time.perf_counter()-t0:5.1f}s | extracted {len(rows):5d} windows "
                    f"(skipped {len(skipped)})",
                    flush=True,
                )

    df = pd.DataFrame(rows)
    iq_all = np.concatenate(iq_chunks, axis=0)
    ts_all = np.concatenate(ts_chunks, axis=0)

    npz_path = OUT_DIR / "ehunam_pretrain_corpus.npz"
    csv_path = OUT_DIR / "ehunam_index.csv"
    np.savez_compressed(npz_path, iq=iq_all, ts=ts_all)
    df.to_csv(csv_path, index=False)

    print(f"\nSaved EHUNAM index: {csv_path} ({len(df)} windows)")
    print(f"Saved EHUNAM I/Q archive: {npz_path} ({npz_path.stat().st_size / (1024*1024):.2f} MB)")
    if skipped:
        print(f"Skipped {len(skipped)} corrupt/truncated file(s):", skipped[:5])
    print("\nBreakdown by Environment & Application:")
    print(df.groupby(["environment", "app", "label"]).size().to_string())
    return df, npz_path


if __name__ == "__main__":
    build_ehunam_corpus()
