"""Shared raw 384-byte CSI sequence & time-subcarrier grid tensor extraction for Presence v3 DL.

Extracts 4 physics-motivated channels across all 192 I/Q subcarrier pairs without RSSI or packet-count leakage:
  0: amp_centered  - Per-window subcarrier-detrended amplitude (removes static multipath DC drift)
  1: delta_amp     - Packet-to-packet amplitude change |A_t - A_{t-1}| (instantaneous motion energy)
  2: cphi_disp     - CFO/SFO-cancelled adjacent-subcarrier conjugate phase dispersion
  3: amp_profile   - Per-packet AGC-normalized spectral fading shape across 192 CSI pairs
"""
from __future__ import annotations

import base64
from typing import Iterable

import numpy as np

HEADER_BYTES = 20
PAYLOAD_BYTES = 384
DATAGRAM_BYTES = HEADER_BYTES + PAYLOAD_BYTES
MAGIC_V1 = bytes.fromhex("010011c5")
NUM_SUBCARRIERS = 192
NUM_CHANNELS = 4
DEFAULT_MAX_SEQ_LEN = 64
DEFAULT_GRID_LEN = 48


def parse_csi_384(raw_or_b64: bytes | str) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Decode a 404-byte CSI v1 UDP datagram into (imag, real, rssi_dbm, noise_dbm)."""
    raw = base64.b64decode(raw_or_b64, validate=True) if isinstance(raw_or_b64, str) else raw_or_b64
    if len(raw) != DATAGRAM_BYTES or raw[:4] != MAGIC_V1:
        raise ValueError(f"Expected 404-byte CSI v1 datagram, got {len(raw)} bytes")
    # Firmware stores int8 (imag, real) pairs; cast to float32 before squaring to prevent int8 overflow.
    pairs = np.frombuffer(raw, dtype=np.int8, offset=HEADER_BYTES).astype(np.float32).reshape(NUM_SUBCARRIERS, 2)
    rssi = raw[16] if raw[16] < 128 else raw[16] - 256
    noise = raw[17] if raw[17] < 128 else raw[17] - 256
    return pairs[:, 0], pairs[:, 1], rssi, noise


def compute_packet_channels(imag: np.ndarray, real: np.ndarray) -> np.ndarray:
    """Compute (N, 4, 192) per-packet CSI channels from (N, 192) imag and real arrays."""
    amp = np.hypot(imag, real)  # (N, 192)

    # Ch 0: Subcarrier-detrended amplitude with smooth arcsinh spike compression
    # (linear for micro-motions |x| < 1, logarithmic for heavy-tailed RF collision spikes)
    amp_centered = np.arcsinh((amp - amp.mean(axis=0, keepdims=True)) / 3.0)

    # Ch 1: Temporal amplitude difference |A_t - A_{t-1}| with arcsinh compression
    if len(amp) >= 2:
        diffs = np.arcsinh(np.abs(np.diff(amp, axis=0)) / 3.0)
        first_diff = diffs.mean(axis=0, keepdims=True)
        delta_amp = np.concatenate([first_diff, diffs], axis=0)
    else:
        delta_amp = np.zeros_like(amp)

    # Ch 2: CFO/SFO-cancelled conjugate multiplication H_k * conj(H_{k+1}) dispersion
    real_next = np.concatenate([real[:, 1:], real[:, -2:-1]], axis=1)
    imag_next = np.concatenate([imag[:, 1:], imag[:, -2:-1]], axis=1)
    amp_next = np.concatenate([amp[:, 1:], amp[:, -2:-1]], axis=1)
    denom = amp * amp_next + 1.0
    c_cos = (real * real_next + imag * imag_next) / denom
    c_sin = (imag * real_next - real * imag_next) / denom
    cphi_disp = np.hypot(
        c_cos - c_cos.mean(axis=0, keepdims=True),
        c_sin - c_sin.mean(axis=0, keepdims=True),
    ) * 2.0

    # Ch 3: Per-packet AGC-normalized spectral multipath profile
    pkt_mean = amp.mean(axis=1, keepdims=True)
    pkt_std = amp.std(axis=1, keepdims=True) + 0.5
    amp_profile = (amp - pkt_mean) / pkt_std

    return np.stack([amp_centered, delta_amp, cphi_disp, amp_profile], axis=1).astype(np.float32)


def _interpolate_uniform_grid(feats: np.ndarray, times_ns: np.ndarray, grid_len: int) -> np.ndarray:
    """Vectorized 1D linear interpolation of (N, C, S) onto uniform grid (C, grid_len, S)."""
    n = len(times_ns)
    if n == 1:
        return np.repeat(feats, grid_len, axis=0).transpose(1, 0, 2).astype(np.float32)
    tau = (times_ns - times_ns[0]).astype(np.float64) / 1e9
    span = max(float(tau[-1]), 1e-6)
    # Enforce non-decreasing timestamps for searchsorted
    tau = np.maximum.accumulate(tau)
    grid_t = np.linspace(0.0, span, grid_len, dtype=np.float64)
    idx_hi = np.clip(np.searchsorted(tau, grid_t, side="right"), 1, n - 1)
    idx_lo = idx_hi - 1
    dt = np.maximum(tau[idx_hi] - tau[idx_lo], 1e-9)
    w = ((grid_t - tau[idx_lo]) / dt)[:, None, None].astype(np.float32)
    interp = (1.0 - w) * feats[idx_lo] + w * feats[idx_hi]  # (grid_len, C, S)
    return interp.transpose(1, 0, 2).astype(np.float32)


def packets_to_window_tensors(
    packets: Iterable[tuple[int, bytes | str, float | int]],
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    grid_len: int = DEFAULT_GRID_LEN,
) -> dict[str, np.ndarray]:
    """Convert raw 3s window packets [(timestamp_ns, raw_or_b64, rssi), ...] into DL tensors.

    Returns:
      x_seq:  (4, max_seq_len, 192) float32 padded packet sequence
      dt_rel: (max_seq_len,) float32 relative step (normalized so window mean dt_rel == 1.0)
      mask:   (max_seq_len,) float32 1.0 for valid steps, 0.0 for padding
      x_grid: (4, grid_len, 192) float32 uniform temporal grid
    """
    pkt_list = list(packets)
    if len(pkt_list) < 2:
        raise ValueError(f"Window requires at least 2 CSI 384B packets, got {len(pkt_list)}")

    # Stable chronological order
    order = np.argsort([int(p[0]) for p in pkt_list], kind="stable")
    times_ns = np.empty(len(pkt_list), dtype=np.int64)
    imags = np.empty((len(pkt_list), NUM_SUBCARRIERS), dtype=np.float32)
    reals = np.empty((len(pkt_list), NUM_SUBCARRIERS), dtype=np.float32)

    for out_i, src_i in enumerate(order):
        ts, payload = int(pkt_list[src_i][0]), pkt_list[src_i][1]
        im, re, _, _ = parse_csi_384(payload)
        times_ns[out_i] = ts
        imags[out_i] = im
        reals[out_i] = re

    feats = compute_packet_channels(imags, reals)  # (N, 4, 192)
    x_grid = _interpolate_uniform_grid(feats, times_ns, grid_len=grid_len)  # (4, grid_len, 192)

    n = len(times_ns)
    x_seq = np.zeros((NUM_CHANNELS, max_seq_len, NUM_SUBCARRIERS), dtype=np.float32)
    dt_rel = np.ones(max_seq_len, dtype=np.float32)
    mask = np.zeros(max_seq_len, dtype=np.float32)

    if n <= max_seq_len:
        sel_feats = feats
        sel_times = times_ns
        valid_len = n
    else:
        idx = np.linspace(0, n - 1, max_seq_len, dtype=int)
        sel_feats = feats[idx]
        sel_times = times_ns[idx]
        valid_len = max_seq_len

    x_seq[:, :valid_len, :] = sel_feats.transpose(1, 0, 2)
    mask[:valid_len] = 1.0

    if valid_len > 1 and sel_times[-1] > sel_times[0]:
        raw_dt = np.diff(sel_times).astype(np.float64)
        mean_dt = max(float(sel_times[-1] - sel_times[0]) / (valid_len - 1), 1.0)
        dt_rel[0] = 1.0
        dt_rel[1:valid_len] = np.clip(raw_dt / mean_dt, 0.05, 5.0).astype(np.float32)

    return {
        "x_seq": x_seq,
        "dt_rel": dt_rel,
        "mask": mask,
        "x_grid": x_grid,
        "packet_count": np.int32(n),
    }


def synthesize_fan_machine_iq(
    w_iq: np.ndarray,
    w_ts_ns: np.ndarray,
    rng: np.random.Generator,
    mode: int | None = None,
) -> np.ndarray:
    """Inject physics-grounded non-human mechanical/fan micro-Doppler interference onto an EMPTY I/Q window.

    Simulates rank-1 periodic multipath scatterers (rotating fan blades, oscillating stand fan, or
    vibrating AC/appliance motor) at exact packet timestamps w_ts_ns so aliasing at 10-18 Hz matches
    real hardware. Ground-truth target remains 0 (EMPTY / NO HUMAN) to suppress fan false alarms.
    """
    im = w_iq[:, :, 0].astype(np.float32)
    re = w_iq[:, :, 1].astype(np.float32)
    t_s = (w_ts_ns - w_ts_ns[0]).astype(np.float64) / 1e9  # (N,)
    k_idx = np.arange(NUM_SUBCARRIERS, dtype=np.float32)

    if mode is None:
        mode = int(rng.integers(0, 3))

    # Localized multipath delay tap across subcarriers (rank-1 spatial signature of a fixed machine)
    center_k = float(rng.uniform(24.0, 168.0))
    width_k = float(rng.uniform(45.0, 140.0))
    env_k = np.cos(np.clip((k_idx - center_k) / width_k, -1.0, 1.0) * (np.pi / 2.0)) ** 2
    delay_tau = float(rng.uniform(0.5, 4.5))
    tap_phase = -2.0 * np.pi * delay_tau * (k_idx / NUM_SUBCARRIERS) + float(rng.uniform(0, 2 * np.pi))
    g_re = (env_k * np.cos(tap_phase))[None, :]  # (1, 192)
    g_im = (env_k * np.sin(tap_phase))[None, :]

    amp_scale = float(rng.uniform(2.2, 6.0))  # Matches or exceeds human motion energy to challenge models

    if mode == 0:
        # Mode 0: Rotating electric fan blades (3-5 blades, blade-pass freq 12-45 Hz + harmonics)
        f0 = float(rng.uniform(12.0, 45.0))
        mod_re = np.zeros_like(t_s)
        mod_im = np.zeros_like(t_s)
        for h in (1, 2, 3):
            phi = float(rng.uniform(0, 2 * np.pi))
            ang = 2.0 * np.pi * (h * f0) * t_s + phi
            mod_re += (1.0 / h) * np.cos(ang)
            mod_im += (1.0 / h) * np.sin(ang)
    elif mode == 1:
        # Mode 1: Oscillating stand fan / AC louver (fast blade spin + slow periodic head sweep)
        f0 = float(rng.uniform(15.0, 38.0))
        f_sweep = float(rng.uniform(0.08, 0.16))
        sweep_env = 0.55 + 0.45 * np.sin(2.0 * np.pi * f_sweep * t_s + float(rng.uniform(0, 2 * np.pi)))
        ang = 2.0 * np.pi * f0 * t_s + float(rng.uniform(0, 2 * np.pi))
        mod_re = sweep_env * (np.cos(ang) + 0.4 * np.cos(2.0 * ang))
        mod_im = sweep_env * (np.sin(ang) + 0.4 * np.sin(2.0 * ang))
    else:
        # Mode 2: Vibrating motor / compressor / exhaust fan (steady narrowband 3.5-9.5 Hz harmonic)
        f_vib = float(rng.uniform(3.5, 9.5))
        phi = float(rng.uniform(0, 2 * np.pi))
        ang = 2.0 * np.pi * f_vib * t_s + phi
        mod_re = np.cos(ang) + 0.3 * np.cos(2.0 * ang + 0.5)
        mod_im = np.sin(ang) + 0.3 * np.sin(2.0 * ang + 0.5)

    m_re = (amp_scale * mod_re)[:, None].astype(np.float32)
    m_im = (amp_scale * mod_im)[:, None].astype(np.float32)

    # Complex multipath addition: H_total = H_empty + m(t) * g(k)
    delta_re = m_re * g_re - m_im * g_im
    delta_im = m_re * g_im + m_im * g_re

    out_im = np.clip(np.round(im + delta_im), -127, 127).astype(np.int8)
    out_re = np.clip(np.round(re + delta_re), -127, 127).astype(np.int8)
    return np.stack([out_im, out_re], axis=-1)

