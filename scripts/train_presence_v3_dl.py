"""Direction 1 Two-Stage Training Pipeline for Presence v3 Deep Learning (5 Architectures):

Stage 1A (Self-Supervised Foundation):
  - Pretrains 2D Time-Subcarrier Masked Autoencoder (CSI-MAE) on ~7,100+ multi-room EHUNAM + out-of-session ESP32 windows.
Stage 1B (Multi-Room + Anti-Machine / Fan False-Alarm Pretraining):
  - Pretrains ALL 5 DL backbones (ModernTCN, CfC, TinyPatchConformer, CSI-MAE, DeepSVDD-VAE) on EHUNAM
    across 4 environments (Basement, Lab, Storage, Classroom) + physics-based Rotating Fan / Motor interference
    explicitly taught as target=0 (EMPTY / NO HUMAN) to suppress mechanical false alarms.
Stage 2 (ESP32-S3 Hardware Fine-Tuning & Rigorous Evaluation):
  - Fine-tunes all 5 Stage-1 backbones onto real ESP32-S3 CSI (5-Block Temporal CV + Full Production Checkpoints
    + Baseline v1 30-min Drift & Cross-Session Transfer) with differential LR and anti-fan replay regularization.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "6")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset

torch.set_num_threads(6)

from csi_tensor_v3 import (
    DEFAULT_GRID_LEN,
    DEFAULT_MAX_SEQ_LEN,
    _interpolate_uniform_grid,
    compute_packet_channels,
    synthesize_fan_machine_iq,
)
from dl_models_v3 import (
    CSI_MAE_Classifier,
    DeepSVDD_VAE_OOD,
    MODEL_REGISTRY,
    count_parameters,
)

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "processed" / "presence_v3_dl"
MODEL_DIR = ROOT / "models" / "presence_v3_dl"
PLOT_DIR = PROC_DIR / "plots"
MODEL_ORDER = [
    "ModernTCN_SE_Attn",
    "CfC_ContinuousRNN",
    "TinyPatchConformer",
    "CSI_MAE_Classifier",
    "DeepSVDD_VAE_OOD",
]


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def raw_window_to_tensors(
    w_iq: np.ndarray,
    w_ts: np.ndarray,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    grid_len: int = DEFAULT_GRID_LEN,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    im = w_iq[:, :, 0].astype(np.float32)
    re = w_iq[:, :, 1].astype(np.float32)
    feats = compute_packet_channels(im, re)  # (N, 4, 192)
    x_grid = _interpolate_uniform_grid(feats, w_ts, grid_len=grid_len)

    n = len(w_ts)
    x_seq = np.zeros((4, max_seq_len, 192), dtype=np.float32)
    dt_rel = np.ones(max_seq_len, dtype=np.float32)
    mask = np.zeros(max_seq_len, dtype=np.float32)

    if n <= max_seq_len:
        sel_feats, sel_ts, valid_len = feats, w_ts, n
    else:
        idx = np.linspace(0, n - 1, max_seq_len, dtype=int)
        sel_feats, sel_ts, valid_len = feats[idx], w_ts[idx], max_seq_len

    x_seq[:, :valid_len, :] = sel_feats.transpose(1, 0, 2)
    mask[:valid_len] = 1.0
    if valid_len > 1 and sel_ts[-1] > sel_ts[0]:
        raw_dt = np.diff(sel_ts).astype(np.float64)
        mean_dt = max(float(sel_ts[-1] - sel_ts[0]) / (valid_len - 1), 1.0)
        dt_rel[1:valid_len] = np.clip(raw_dt / mean_dt, 0.05, 5.0).astype(np.float32)
    return x_seq, dt_rel, mask, x_grid


def load_all_tensors() -> tuple[pd.DataFrame, dict[str, np.ndarray], np.ndarray, np.ndarray]:
    df = pd.read_csv(PROC_DIR / "windows_index.csv")
    arc = np.load(PROC_DIR / "csi_iq_corpus.npz")
    iq, ts = arc["iq"], arc["ts"]

    n_win = len(df)
    x_seq = np.empty((n_win, 4, DEFAULT_MAX_SEQ_LEN, 192), dtype=np.float16)
    dt_rel = np.empty((n_win, DEFAULT_MAX_SEQ_LEN), dtype=np.float32)
    mask = np.empty((n_win, DEFAULT_MAX_SEQ_LEN), dtype=np.float32)
    x_grid = np.empty((n_win, 4, DEFAULT_GRID_LEN, 192), dtype=np.float16)

    for i, row in enumerate(df.itertuples()):
        s, d, m, g = raw_window_to_tensors(iq[row.pkt_start : row.pkt_end], ts[row.pkt_start : row.pkt_end])
        x_seq[i] = s.astype(np.float16)
        dt_rel[i] = d
        mask[i] = m
        x_grid[i] = g.astype(np.float16)

    return df, {"x_seq": x_seq, "dt_rel": dt_rel, "mask": mask, "x_grid": x_grid}, iq, ts


def load_ehunam_pretrain_tensors(fan_aug_count: int = 1200, seed: int = 2026) -> tuple[pd.DataFrame, dict[str, np.ndarray]] | None:
    idx_path = PROC_DIR / "ehunam_index.csv"
    npz_path = PROC_DIR / "ehunam_pretrain_corpus.npz"
    if not idx_path.exists() or not npz_path.exists():
        return None

    eh_df = pd.read_csv(idx_path)
    eh_df = eh_df[eh_df["target"].isin([0, 1])].reset_index(drop=True)
    arc = np.load(npz_path)
    iq, ts = arc["iq"], arc["ts"]

    rng = np.random.default_rng(seed)
    empty_rows = eh_df[eh_df["target"] == 0]
    chosen_empty = empty_rows.sample(n=min(fan_aug_count, len(empty_rows)), replace=len(empty_rows) < fan_aug_count, random_state=seed)

    n_real = len(eh_df)
    n_fan = len(chosen_empty)
    n_tot = n_real + n_fan

    x_seq = np.empty((n_tot, 4, DEFAULT_MAX_SEQ_LEN, 192), dtype=np.float16)
    dt_rel = np.empty((n_tot, DEFAULT_MAX_SEQ_LEN), dtype=np.float32)
    mask = np.empty((n_tot, DEFAULT_MAX_SEQ_LEN), dtype=np.float32)
    x_grid = np.empty((n_tot, 4, DEFAULT_GRID_LEN, 192), dtype=np.float16)
    y = np.empty(n_tot, dtype=np.int64)
    is_fan = np.zeros(n_tot, dtype=bool)

    for i, row in enumerate(eh_df.itertuples()):
        s, d, m, g = raw_window_to_tensors(iq[row.pkt_start : row.pkt_end], ts[row.pkt_start : row.pkt_end])
        x_seq[i] = s.astype(np.float16)
        dt_rel[i] = d
        mask[i] = m
        x_grid[i] = g.astype(np.float16)
        y[i] = int(row.target)

    for j, row in enumerate(chosen_empty.itertuples()):
        out_i = n_real + j
        w_iq = iq[row.pkt_start : row.pkt_end]
        w_ts = ts[row.pkt_start : row.pkt_end]
        fan_iq = synthesize_fan_machine_iq(w_iq, w_ts, rng, mode=j % 3)
        s, d, m, g = raw_window_to_tensors(fan_iq, w_ts)
        x_seq[out_i] = s.astype(np.float16)
        dt_rel[out_i] = d
        mask[out_i] = m
        x_grid[out_i] = g.astype(np.float16)
        y[out_i] = 0  # Explicitly teach fan/machine vibration in empty room == 0 (NO HUMAN)
        is_fan[out_i] = True

    meta_out = pd.concat(
        [
            eh_df[["session", "campaign", "environment", "app", "target"]].assign(is_fan=False),
            chosen_empty[["session", "campaign", "environment", "app", "target"]].assign(app="E_FAN_SIM", target=0, is_fan=True),
        ],
        ignore_index=True,
    )
    return meta_out, {"x_seq": x_seq, "dt_rel": dt_rel, "mask": mask, "x_grid": x_grid, "y": y, "is_fan": is_fan}


def build_packet_dropout_views(
    df_sub: pd.DataFrame,
    iq: np.ndarray,
    ts: np.ndarray,
    drop_rates: tuple[float, ...] = (0.20,),
    seed: int = 42,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    seqs, dts, masks, grids, ys = [], [], [], [], []
    for row in df_sub.itertuples():
        w_iq = iq[row.pkt_start : row.pkt_end]
        w_ts = ts[row.pkt_start : row.pkt_end]
        n = len(w_ts)
        for rate in drop_rates:
            keep_n = max(16, int(round(n * (1.0 - rate))))
            if keep_n < n:
                keep_idx = np.sort(rng.choice(n, size=keep_n, replace=False))
                s, d, m, g = raw_window_to_tensors(w_iq[keep_idx], w_ts[keep_idx])
            else:
                s, d, m, g = raw_window_to_tensors(w_iq, w_ts)
            seqs.append(s.astype(np.float16))
            dts.append(d)
            masks.append(m)
            grids.append(g.astype(np.float16))
            ys.append(int(row.target))
    return {
        "x_seq": np.stack(seqs, axis=0),
        "dt_rel": np.stack(dts, axis=0),
        "mask": np.stack(masks, axis=0),
        "x_grid": np.stack(grids, axis=0),
        "y": np.array(ys, dtype=np.int64),
    }


def build_fan_machine_views(
    df_empty: pd.DataFrame,
    iq: np.ndarray,
    ts: np.ndarray,
    copies_per_window: int = 1,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Generate leak-free EMPTY + Fan/Machine interference views strictly from provided EMPTY rows."""
    rng = np.random.default_rng(seed)
    seqs, dts, masks, grids = [], [], [], []
    mode_cursor = 0
    for row in df_empty.itertuples():
        w_iq = iq[row.pkt_start : row.pkt_end]
        w_ts = ts[row.pkt_start : row.pkt_end]
        for _ in range(copies_per_window):
            fan_iq = synthesize_fan_machine_iq(w_iq, w_ts, rng, mode=mode_cursor % 3)
            mode_cursor += 1
            s, d, m, g = raw_window_to_tensors(fan_iq, w_ts)
            seqs.append(s.astype(np.float16))
            dts.append(d)
            masks.append(m)
            grids.append(g.astype(np.float16))
    return {
        "x_seq": np.stack(seqs, axis=0),
        "dt_rel": np.stack(dts, axis=0),
        "mask": np.stack(masks, axis=0),
        "x_grid": np.stack(grids, axis=0),
        "y": np.zeros(len(seqs), dtype=np.int64),
    }


def compute_metrics(y_true: np.ndarray, probs_occ: np.ndarray) -> dict[str, float]:
    preds = (probs_occ >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "balanced_acc": float(balanced_accuracy_score(y_true, preds)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probs_occ)),
    }


def fit_model_normalization(
    model: nn.Module, x_seq_tr: torch.Tensor, mask_tr: torch.Tensor, x_grid_tr: torch.Tensor
) -> None:
    if hasattr(model, "stem") and hasattr(model.stem, "fit_energy_stats"):
        if model.model_type == "seq":
            model.stem.fit_energy_stats([x_seq_tr], [mask_tr])
        else:
            model.stem.fit_energy_stats([x_grid_tr], None)
    elif isinstance(model, CSI_MAE_Classifier):
        model.fit_energy_stats([x_grid_tr])


def pretrain_csi_mae(
    ssl_grids: np.ndarray, epochs: int = 16, batch_size: int = 128, lr: float = 1.6e-3, seed: int = 42
) -> tuple[CSI_MAE_Classifier, list[float]]:
    """Self-supervised 2D Time-Subcarrier Masked Autoencoder pretraining across EHUNAM + ESP32."""
    seed_everything(seed)
    model = CSI_MAE_Classifier()
    n_tot = len(ssl_grids)
    # Fit patch energy stats on a representative slice to avoid excess RAM copy
    stat_sl = ssl_grids[:: max(1, n_tot // 1024)]
    model.fit_energy_stats([torch.from_numpy(stat_sl.astype(np.float32))])

    idx_all = np.arange(n_tot)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    losses = []
    model.train()
    for _ in range(epochs):
        rng.shuffle(idx_all)
        ep_loss, total = 0.0, 0
        for start in range(0, n_tot, batch_size):
            sl = idx_all[start : start + batch_size]
            xb = torch.from_numpy(ssl_grids[sl].astype(np.float32))
            opt.zero_grad(set_to_none=True)
            loss, _ = model.forward_mae(xb, mask_ratio=0.50)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item()) * len(sl)
            total += len(sl)
        sched.step()
        losses.append(ep_loss / max(total, 1))
    return model, losses


def train_single_model(
    model_name: str,
    train_data: dict[str, np.ndarray],
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 1.4e-3,
    pretrained_init: nn.Module | None = None,
    seed: int = 42,
) -> nn.Module:
    seed_everything(seed)
    if pretrained_init is not None:
        model = copy.deepcopy(pretrained_init)
    else:
        model = MODEL_REGISTRY[model_name]()

    n_base = len(train_data["y_base"])
    stat_step = max(1, n_base // 1024)
    x_seq_stat = torch.from_numpy(train_data["x_seq_base"][::stat_step].astype(np.float32))
    mask_stat = torch.from_numpy(train_data["mask_base"][::stat_step].astype(np.float32))
    x_grid_stat = torch.from_numpy(train_data["x_grid_base"][::stat_step].astype(np.float32))
    fit_model_normalization(model, x_seq_stat, mask_stat, x_grid_stat)

    y_tr_np = train_data["y"].astype(np.int64)
    counts = torch.bincount(torch.from_numpy(y_tr_np), minlength=2).float().clamp(min=1.0)
    class_weights = (counts.sum() / (2.0 * counts)).to(torch.float32)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.03)

    # Empty-Room Hypersphere & VAE manifold initialization/adaptation for DeepSVDD_VAE_OOD
    if isinstance(model, DeepSVDD_VAE_OOD):
        empty_base_idx = np.where(train_data["y_base"] == 0)[0]
        if len(empty_base_idx) >= 4:
            empty_sl = empty_base_idx[:: max(1, len(empty_base_idx) // 512)]
            empty_grids = torch.from_numpy(train_data["x_grid_base"][empty_sl].astype(np.float32))
            w_epochs = 4 if pretrained_init is not None else 12
            w_lr = 6e-4 if pretrained_init is not None else 1.5e-3
            w_loader = DataLoader(TensorDataset(empty_grids), batch_size=min(64, len(empty_grids)), shuffle=True)
            w_opt = torch.optim.AdamW(
                list(model.stem.parameters())
                + list(model.enc_conv.parameters())
                + list(model.fc_mu.parameters())
                + list(model.fc_logvar.parameters())
                + list(model.dec_fc.parameters())
                + list(model.dec_conv.parameters()),
                lr=w_lr,
                weight_decay=1e-3,
            )
            model.train()
            for _ in range(w_epochs):
                for (eg,) in w_loader:
                    w_opt.zero_grad(set_to_none=True)
                    mu, logvar = model.encode(eg)
                    z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
                    rec = model.decode(z)
                    tgt = model._compress_target(eg)
                    rec_loss = F.mse_loss(rec, tgt)
                    kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
                    (rec_loss + 0.02 * kl).backward()
                    w_opt.step()
            model.eval()
            with torch.no_grad():
                mu_e, _ = model.encode(empty_grids)
                model.svdd_center.copy_(mu_e.mean(dim=0))
                model.center_empty.copy_(mu_e.mean(dim=0))
                model.var_empty.copy_(mu_e.var(dim=0, unbiased=False).clamp(min=0.05))
                occ_base_idx = np.where(train_data["y_base"] == 1)[0]
                if len(occ_base_idx) >= 4:
                    occ_sl = occ_base_idx[:: max(1, len(occ_base_idx) // 512)]
                    mu_o, _ = model.encode(torch.from_numpy(train_data["x_grid_base"][occ_sl].astype(np.float32)))
                    model.center_occupied.copy_(mu_o.mean(dim=0))
                    model.var_occupied.copy_(mu_o.var(dim=0, unbiased=False).clamp(min=0.05))

    # Differential LR when fine-tuning from Stage-1 EHUNAM / SSL pretrained backbone
    if pretrained_init is not None:
        head_prefixes = ("head.", "cls_head.", "mu_norm.")
        backbone_params = [p for n, p in model.named_parameters() if not n.startswith(head_prefixes)]
        head_params = [p for n, p in model.named_parameters() if n.startswith(head_prefixes)]
        opt = torch.optim.AdamW(
            [{"params": backbone_params, "lr": lr * 0.45}, {"params": head_params, "lr": lr}],
            weight_decay=1.5e-2,
        )
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1.5e-2)

    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

    n_tr = len(y_tr_np)
    tr_order = np.arange(n_tr)
    rng = np.random.default_rng(seed)
    swa_states: list[dict[str, torch.Tensor]] = []
    swa_start = max(1, epochs - 4)

    for ep in range(epochs):
        model.train()
        rng.shuffle(tr_order)
        for start in range(0, n_tr, batch_size):
            sl = tr_order[start : start + batch_size]
            yb = torch.from_numpy(y_tr_np[sl])
            opt.zero_grad(set_to_none=True)

            if model.model_type == "seq":
                ms = torch.from_numpy(train_data["mask"][sl].astype(np.float32))
                t_trim = max(2, int(ms.sum(dim=1).max().item()))
                xs = torch.from_numpy(train_data["x_seq"][sl, :, :t_trim, :].astype(np.float32))
                dts = torch.from_numpy(train_data["dt_rel"][sl, :t_trim].astype(np.float32))
                ms = ms[:, :t_trim]
                noise = torch.randn_like(xs) * 0.025 * ms.unsqueeze(1).unsqueeze(-1)
                logits = model(xs + noise, dts, ms)
                loss = criterion(logits, yb)
            else:
                xg = torch.from_numpy(train_data["x_grid"][sl].astype(np.float32))
                xg_noisy = xg + torch.randn_like(xg) * 0.025
                if isinstance(model, DeepSVDD_VAE_OOD):
                    det = model.forward_details(xg_noisy)
                    cls_loss = criterion(det["logits"], yb)
                    rec_loss = det["recon_err"].mean()
                    kl = -0.5 * torch.mean(1.0 + det["logvar"] - det["mu"].pow(2) - det["logvar"].exp())
                    dist = torch.sqrt(det["svdd_raw"] + 1e-6)
                    is_empty = (yb == 0).float()
                    svdd_loss = (is_empty * dist.pow(2) + (1.0 - is_empty) * F.relu(2.0 - dist).pow(2)).mean()
                    loss = cls_loss + 0.25 * rec_loss + 0.01 * kl + 0.15 * svdd_loss
                else:
                    logits = model(xg_noisy)
                    loss = criterion(logits, yb)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        if ep >= swa_start:
            swa_states.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

    if swa_states:
        avg_state = {}
        for k in swa_states[0]:
            if swa_states[0][k].is_floating_point():
                avg_state[k] = torch.stack([s[k] for s in swa_states], dim=0).mean(dim=0)
            else:
                avg_state[k] = swa_states[-1][k]
        model.load_state_dict(avg_state)

    # Calibrate decoupled OOD Mahalanobis manifold strictly on clean base split
    if isinstance(model, DeepSVDD_VAE_OOD):
        model.eval()
        with torch.no_grad():
            cal_sl = np.arange(0, n_base, max(1, n_base // 1024))
            xg_cal = torch.from_numpy(train_data["x_grid_base"][cal_sl].astype(np.float32))
            y_cal = torch.from_numpy(train_data["y_base"][cal_sl].astype(np.int64))
            mu_all, _ = model.encode(xg_cal)
            for cls_val, c_buf, v_buf in (
                (0, model.center_empty, model.var_empty),
                (1, model.center_occupied, model.var_occupied),
            ):
                m_cls = mu_all[y_cal == cls_val]
                if len(m_cls) >= 4:
                    c_buf.copy_(m_cls.mean(dim=0))
                    v_buf.copy_(m_cls.var(dim=0, unbiased=False).clamp(min=0.05))
            det_clean = model.forward_details(xg_cal)
            q99 = float(torch.quantile(det_clean["ood_score"], 0.99).item())
            model.ood_threshold.copy_(torch.tensor(q99))

    model.eval()
    return model


@torch.no_grad()
def predict_probs(
    model: nn.Module, tensors: dict[str, np.ndarray], indices: np.ndarray | None = None
) -> np.ndarray:
    model.eval()
    n_items = len(tensors["x_grid"]) if indices is None else len(indices)
    idx_arr = np.arange(n_items) if indices is None else indices
    probs = []
    bs = 128
    for start in range(0, n_items, bs):
        sl = idx_arr[start : start + bs]
        if model.model_type == "seq":
            ms = torch.from_numpy(tensors["mask"][sl].astype(np.float32))
            t_trim = max(2, int(ms.sum(dim=1).max().item()))
            xs = torch.from_numpy(tensors["x_seq"][sl, :, :t_trim, :].astype(np.float32))
            dt = torch.from_numpy(tensors["dt_rel"][sl, :t_trim].astype(np.float32))
            logits = model(xs, dt, ms[:, :t_trim])
        else:
            xg = torch.from_numpy(tensors["x_grid"][sl].astype(np.float32))
            logits = model(xg)
        p = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        probs.append(p)
    return np.concatenate(probs, axis=0)


def make_esp32_finetune_pack(
    df: pd.DataFrame,
    tensors: dict[str, np.ndarray],
    iq: np.ndarray,
    ts: np.ndarray,
    train_indices: np.ndarray,
    ehunam_pack: tuple[pd.DataFrame, dict[str, np.ndarray]] | None,
    include_antifan: bool = True,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    y_base = df.iloc[train_indices]["target"].to_numpy(dtype=np.int64)
    aug = build_packet_dropout_views(df.iloc[train_indices], iq, ts, drop_rates=(0.20,), seed=seed)

    xs_parts = [tensors["x_seq"][train_indices], aug["x_seq"]]
    dt_parts = [tensors["dt_rel"][train_indices], aug["dt_rel"]]
    ms_parts = [tensors["mask"][train_indices], aug["mask"]]
    xg_parts = [tensors["x_grid"][train_indices], aug["x_grid"]]
    y_parts = [y_base, aug["y"]]

    if include_antifan:
        empty_sub = df.iloc[train_indices]
        empty_sub = empty_sub[empty_sub["target"] == 0]
        if len(empty_sub) > 0:
            fan_views = build_fan_machine_views(empty_sub, iq, ts, copies_per_window=1, seed=seed + 500)
            xs_parts.append(fan_views["x_seq"])
            dt_parts.append(fan_views["dt_rel"])
            ms_parts.append(fan_views["mask"])
            xg_parts.append(fan_views["x_grid"])
            y_parts.append(fan_views["y"])

        # Anti-forgetting replay buffer from EHUNAM (48 Empty/Fan + 48 Human across 4 rooms)
        if ehunam_pack is not None:
            _, eh_t = ehunam_pack
            rng = np.random.default_rng(seed + 900)
            eh_e = np.where(eh_t["y"] == 0)[0]
            eh_o = np.where(eh_t["y"] == 1)[0]
            if len(eh_e) >= 24 and len(eh_o) >= 24:
                rep_idx = np.concatenate([
                    rng.choice(eh_e, size=min(48, len(eh_e)), replace=False),
                    rng.choice(eh_o, size=min(48, len(eh_o)), replace=False),
                ])
                xs_parts.append(eh_t["x_seq"][rep_idx])
                dt_parts.append(eh_t["dt_rel"][rep_idx])
                ms_parts.append(eh_t["mask"][rep_idx])
                xg_parts.append(eh_t["x_grid"][rep_idx])
                y_parts.append(eh_t["y"][rep_idx])

    return {
        "x_seq_base": tensors["x_seq"][train_indices],
        "mask_base": tensors["mask"][train_indices],
        "x_grid_base": tensors["x_grid"][train_indices],
        "y_base": y_base,
        "x_seq": np.concatenate(xs_parts, axis=0),
        "dt_rel": np.concatenate(dt_parts, axis=0),
        "mask": np.concatenate(ms_parts, axis=0),
        "x_grid": np.concatenate(xg_parts, axis=0),
        "y": np.concatenate(y_parts, axis=0),
    }


def run_stage1_ehunam_pretraining(
    ehunam_pack: tuple[pd.DataFrame, dict[str, np.ndarray]],
    shared_mae_ssl: CSI_MAE_Classifier,
    resume: bool = False,
) -> tuple[dict[str, nn.Module], dict]:
    """Pretrain all 5 DL backbones on EHUNAM (4 rooms) + Anti-Machine/Fan curriculum."""
    eh_meta, eh_t = ehunam_pack
    stage1_path = MODEL_DIR / "ehunam_stage1_backbones.pt"

    rng = np.random.default_rng(2026)
    n_eh = len(eh_meta)
    perm = rng.permutation(n_eh)
    n_val = max(200, int(0.12 * n_eh))
    val_idx = np.sort(perm[:n_val])
    tr_idx = np.sort(perm[n_val:])

    stage1_data = {
        "x_seq_base": eh_t["x_seq"][tr_idx],
        "mask_base": eh_t["mask"][tr_idx],
        "x_grid_base": eh_t["x_grid"][tr_idx],
        "y_base": eh_t["y"][tr_idx],
        "x_seq": eh_t["x_seq"][tr_idx],
        "dt_rel": eh_t["dt_rel"][tr_idx],
        "mask": eh_t["mask"][tr_idx],
        "x_grid": eh_t["x_grid"][tr_idx],
        "y": eh_t["y"][tr_idx],
    }

    cached_sd: dict[str, dict] = {}
    cached_metrics: list[dict] = []
    if resume and stage1_path.exists():
        saved = torch.load(stage1_path, map_location="cpu", weights_only=False)
        cached_sd = saved.get("state_dicts", {})
        cached_metrics = saved.get("metrics", [])

    backbones: dict[str, nn.Module] = {}
    metrics_by_name = {r["model"]: r for r in cached_metrics}
    y_val = eh_t["y"][val_idx]
    fan_val_mask = eh_t["is_fan"][val_idx]

    print(
        f"=== STAGE 1B: Pretraining All 5 DL Backbones on EHUNAM ({len(tr_idx)} train / {len(val_idx)} val, "
        f"4 Rooms + Anti-Machine/Fan) ===",
        flush=True,
    )
    for m_idx, mname in enumerate(MODEL_ORDER):
        if mname in cached_sd and mname in metrics_by_name:
            mod = MODEL_REGISTRY[mname]()
            mod.load_state_dict(cached_sd[mname])
            mod.eval()
            backbones[mname] = mod
            r = metrics_by_name[mname]
            print(
                f"  [Cached] {mname:22s} | EHUNAM Val Acc: {r['ehunam_val_acc']:.2%} (AUC {r['ehunam_val_auc']:.4f}) "
                f"| Fan Reject Acc: {r['ehunam_fan_reject_acc']:.2%}",
                flush=True,
            )
            continue

        t0 = time.perf_counter()
        ep_s1 = 10 if mname != "CfC_ContinuousRNN" else 8
        init_mod = shared_mae_ssl if mname == "CSI_MAE_Classifier" else None
        mod = train_single_model(
            mname,
            stage1_data,
            epochs=ep_s1,
            batch_size=128,
            lr=1.6e-3,
            pretrained_init=init_mod,
            seed=300 + m_idx,
        )
        p_val = predict_probs(mod, eh_t, val_idx)
        m_val = compute_metrics(y_val, p_val)
        fan_rej = float((p_val[fan_val_mask] < 0.5).mean()) if fan_val_mask.any() else 1.0

        row = {
            "model": mname,
            "ehunam_train_windows": int(len(tr_idx)),
            "ehunam_val_windows": int(len(val_idx)),
            "ehunam_val_acc": m_val["accuracy"],
            "ehunam_val_bacc": m_val["balanced_acc"],
            "ehunam_val_auc": m_val["roc_auc"],
            "ehunam_fan_reject_acc": fan_rej,
        }
        backbones[mname] = mod
        cached_sd[mname] = mod.state_dict()
        metrics_by_name[mname] = row
        torch.save({"state_dicts": cached_sd, "metrics": list(metrics_by_name.values())}, stage1_path)
        print(
            f"  {mname:22s} [{time.perf_counter()-t0:4.1f}s] | EHUNAM 4-Room Val Acc: {m_val['accuracy']:.2%} "
            f"(BalAcc {m_val['balanced_acc']:.2%}, AUC {m_val['roc_auc']:.4f}) | Fan/Machine Reject: {fan_rej:.2%}",
            flush=True,
        )

    s1_rows = [metrics_by_name[m] for m in MODEL_ORDER]
    pd.DataFrame(s1_rows).to_csv(PROC_DIR / "ehunam_pretrain_metrics.csv", index=False)
    summary = {
        "ehunam_total_windows": int(n_eh),
        "ehunam_real_windows": int((~eh_t["is_fan"]).sum()),
        "ehunam_fan_machine_windows": int(eh_t["is_fan"].sum()),
        "environments": sorted(eh_meta["environment"].unique().tolist()),
        "campaigns": sorted(eh_meta["campaign"].unique().tolist()),
        "models": metrics_by_name,
    }
    return backbones, summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Resume from cached Stage-1 / fold checkpoints")
    args = parser.parse_args(argv)

    t_start = time.perf_counter()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Loading ESP32-S3 Corpus & EHUNAM Multi-Room Corpus ===", flush=True)
    df, tensors, iq, ts = load_all_tensors()
    ehunam_pack = load_ehunam_pretrain_tensors(fan_aug_count=1200, seed=2026)
    eh_count = len(ehunam_pack[0]) if ehunam_pack is not None else 0
    print(
        f"Loaded {len(df)} ESP32 windows + {eh_count} EHUNAM/Anti-Machine windows in {time.perf_counter() - t_start:.2f}s\n",
        flush=True,
    )

    v2_df = df[df["subset"] == "v2_node1"]
    ssl_esp_idx = df[
        (df["subset"] == "ssl_preroll")
        | ((df["subset"] == "v1_node1") & (df["split"] == "train"))
        | ((df["subset"] == "v1_node2") & (df["split"] == "train"))
    ].index.to_numpy()

    if ehunam_pack is not None:
        _, eh_t = ehunam_pack
        real_eh_grids = eh_t["x_grid"][~eh_t["is_fan"]]
        ssl_grids_all = np.concatenate([real_eh_grids, tensors["x_grid"][ssl_esp_idx]], axis=0)
        ssl_tag = "ehunam_4rooms_plus_esp32_ssl"
    else:
        ssl_grids_all = tensors["x_grid"][ssl_esp_idx]
        ssl_tag = "esp32_ssl_only"

    # --------------------------------------------------------------------------
    # STAGE 1A: Self-Supervised Foundation CSI-MAE Pretraining
    # --------------------------------------------------------------------------
    ssl_ckpt_path = MODEL_DIR / "csi_mae_ssl_pretrained_backbone.pt"
    loaded_ssl = False
    if args.resume and ssl_ckpt_path.exists():
        saved_ssl = torch.load(ssl_ckpt_path, map_location="cpu", weights_only=False)
        if saved_ssl.get("source") == ssl_tag:
            shared_mae_ssl = CSI_MAE_Classifier()
            shared_mae_ssl.load_state_dict(saved_ssl["state_dict"])
            shared_ssl_losses = list(saved_ssl["ssl_losses"])
            loaded_ssl = True
            print(
                f"=== STAGE 1A [Cached]: CSI-MAE SSL ({len(ssl_grids_all)} windows, MSE: {shared_ssl_losses[0]:.4f} -> {shared_ssl_losses[-1]:.4f}) ===\n",
                flush=True,
            )

    if not loaded_ssl:
        print(f"=== STAGE 1A: Self-Supervised Pretraining CSI-MAE on {len(ssl_grids_all)} Multi-Domain Windows ===", flush=True)
        t_ssl = time.perf_counter()
        shared_mae_ssl, shared_ssl_losses = pretrain_csi_mae(
            ssl_grids_all, epochs=16, batch_size=128, lr=1.6e-3, seed=2026
        )
        torch.save(
            {"state_dict": shared_mae_ssl.state_dict(), "ssl_losses": shared_ssl_losses, "source": ssl_tag},
            ssl_ckpt_path,
        )
        print(
            f"  CSI-MAE SSL done in {time.perf_counter()-t_ssl:.1f}s | Masked MSE: {shared_ssl_losses[0]:.4f} -> {shared_ssl_losses[-1]:.4f}\n",
            flush=True,
        )

    # --------------------------------------------------------------------------
    # STAGE 1B: Multi-Room EHUNAM + Anti-Machine Pretraining of All 5 Backbones
    # --------------------------------------------------------------------------
    stage1_backbones: dict[str, nn.Module] = {}
    ehunam_summary: dict = {}
    if ehunam_pack is not None:
        stage1_backbones, ehunam_summary = run_stage1_ehunam_pretraining(
            ehunam_pack, shared_mae_ssl, resume=args.resume
        )
        print("", flush=True)
    else:
        stage1_backbones["CSI_MAE_Classifier"] = shared_mae_ssl

    # --------------------------------------------------------------------------
    # STAGE 2 / BENCHMARK 1: Fine-Tuning on Real ESP32-S3 (5-Block Temporal CV
    #                        + Held-Out ESP32 Fan/Machine False-Alarm Test)
    # --------------------------------------------------------------------------
    print(
        f"=== STAGE 2 (BENCHMARK 1): Fine-Tuning All 5 Pretrained Models on ESP32-S3 ({len(v2_df)} Windows, 5-Block CV) ===",
        flush=True,
    )
    prog_path = PROC_DIR / "_cv_progress.pt"
    if not args.resume and prog_path.exists():
        prog_path.unlink()

    if args.resume and prog_path.exists():
        prog = torch.load(prog_path, map_location="cpu", weights_only=False)
        fold_probs = prog["fold_probs"]
        fold_fan_probs = prog.get("fold_fan_probs", {m: {} for m in MODEL_ORDER})
        fold_targets = prog["fold_targets"]
        saved_holdout_sd = prog.get("holdout_sd", {})
    else:
        fold_probs = {m: {} for m in MODEL_ORDER}
        fold_fan_probs = {m: {} for m in MODEL_ORDER}
        fold_targets = {}
        saved_holdout_sd = {}

    holdout_models: dict[str, nn.Module] = {}
    naive_control_fan_fpr: float | None = None

    for b in range(5):
        te_idx = v2_df[v2_df["block"] == b].index.to_numpy()
        y_te = df.iloc[te_idx]["target"].to_numpy(dtype=np.int64)
        fold_targets[b] = y_te

        # Build strictly held-out ESP32 EMPTY + Fan/Machine test pack from THIS fold's test EMPTY windows!
        te_empty_df = df.iloc[te_idx]
        te_empty_df = te_empty_df[te_empty_df["target"] == 0]
        te_fan_pack = build_fan_machine_views(te_empty_df, iq, ts, copies_per_window=2, seed=8000 + b)

        if (
            all(b in fold_probs.get(m, {}) and b in fold_fan_probs.get(m, {}) for m in MODEL_ORDER)
            and (b != 4 or len(saved_holdout_sd) == len(MODEL_ORDER))
        ):
            if b == 4:
                for mname in MODEL_ORDER:
                    hm = MODEL_REGISTRY[mname]()
                    hm.load_state_dict(saved_holdout_sd[mname])
                    hm.eval()
                    holdout_models[mname] = hm
            print(f"  Fold Block {b} loaded from resume checkpoint.", flush=True)
            continue

        t_fold = time.perf_counter()
        tr_idx = v2_df[v2_df["block"] != b].index.to_numpy()
        train_pack = make_esp32_finetune_pack(
            df, tensors, iq, ts, tr_idx, ehunam_pack=ehunam_pack, include_antifan=True, seed=42 + b
        )

        fold_summary = []
        for m_idx, mname in enumerate(MODEL_ORDER):
            ep_count = 16 if mname != "CfC_ContinuousRNN" else 14
            fitted = train_single_model(
                mname,
                train_pack,
                epochs=ep_count,
                batch_size=64,
                lr=1.3e-3,
                pretrained_init=stage1_backbones.get(mname),
                seed=42 + b * 10 + m_idx,
            )
            p_occ = predict_probs(fitted, tensors, te_idx)
            p_fan = predict_probs(fitted, te_fan_pack, None)
            fold_probs[mname][b] = p_occ
            fold_fan_probs[mname][b] = p_fan
            acc = accuracy_score(y_te, (p_occ >= 0.5).astype(int))
            fan_fpr = float((p_fan >= 0.5).mean())
            fold_summary.append(f"{mname[:9]}={acc:.1%}(FanFPR {fan_fpr:.0%})")
            if b == 4:
                holdout_models[mname] = fitted
                saved_holdout_sd[mname] = fitted.state_dict()

        # On Holdout Block 4, measure a control model WITHOUT EHUNAM/Anti-Fan to quantify False-Alarm reduction!
        if b == 4:
            ctrl_pack = make_esp32_finetune_pack(
                df, tensors, iq, ts, tr_idx, ehunam_pack=None, include_antifan=False, seed=4242
            )
            ctrl_m = train_single_model(
                "ModernTCN_SE_Attn", ctrl_pack, epochs=18, batch_size=64, lr=1.4e-3, pretrained_init=None, seed=4242
            )
            naive_control_fan_fpr = float((predict_probs(ctrl_m, te_fan_pack, None) >= 0.5).mean())

        torch.save(
            {
                "fold_probs": fold_probs,
                "fold_fan_probs": fold_fan_probs,
                "fold_targets": fold_targets,
                "holdout_sd": saved_holdout_sd,
            },
            prog_path,
        )
        print(
            f"  Fold Block {b} ({len(te_idx)} win, {len(te_fan_pack['y'])} fan-test) [{time.perf_counter()-t_fold:.1f}s] | "
            + " | ".join(fold_summary),
            flush=True,
        )

    # Summarize 5-Block CV + Soft-Voting DL Ensemble
    cv_rows = []
    all_eval_names = MODEL_ORDER + ["Presence_v3_DL_Ensemble"]
    for b in range(5):
        fold_probs.setdefault("Presence_v3_DL_Ensemble", {})[b] = np.mean(
            [fold_probs[m][b] for m in MODEL_ORDER], axis=0
        )
        fold_fan_probs.setdefault("Presence_v3_DL_Ensemble", {})[b] = np.mean(
            [fold_fan_probs[m][b] for m in MODEL_ORDER], axis=0
        )

    print("\n--- ESP32-S3 Fine-Tuned 5-Block Temporal CV & Anti-Fan/Machine False-Alarm Summary ---", flush=True)
    if naive_control_fan_fpr is not None:
        print(f"  [Control: Scratch Model WITHOUT EHUNAM/Anti-Fan] Fan/Machine False-Alarm Rate: {naive_control_fan_fpr:.2%}", flush=True)

    for mname in all_eval_names:
        per_fold = [compute_metrics(fold_targets[b], fold_probs[mname][b]) for b in range(5)]
        hold_m = compute_metrics(fold_targets[4], fold_probs[mname][4])
        fan_fprs = [float((fold_fan_probs[mname][b] >= 0.5).mean()) for b in range(5)]
        mean_fan_fpr = float(np.mean(fan_fprs))
        row = {
            "feature_set": "EHUNAM_Pretrain_ESP32_CSI_384B",
            "model": mname,
            "params": count_parameters(MODEL_REGISTRY[mname]())
            if mname in MODEL_REGISTRY
            else sum(count_parameters(MODEL_REGISTRY[x]()) for x in MODEL_ORDER),
            "cv_accuracy_mean": float(np.mean([x["accuracy"] for x in per_fold])),
            "cv_accuracy_std": float(np.std([x["accuracy"] for x in per_fold])),
            "cv_balanced_acc": float(np.mean([x["balanced_acc"] for x in per_fold])),
            "cv_f1": float(np.mean([x["f1"] for x in per_fold])),
            "cv_precision": float(np.mean([x["precision"] for x in per_fold])),
            "cv_recall": float(np.mean([x["recall"] for x in per_fold])),
            "cv_roc_auc": float(np.mean([x["roc_auc"] for x in per_fold])),
            "holdout_block4_acc": hold_m["accuracy"],
            "holdout_block4_bacc": hold_m["balanced_acc"],
            "holdout_block4_f1": hold_m["f1"],
            "holdout_block4_auc": hold_m["roc_auc"],
            "esp32_fan_false_alarm_rate": mean_fan_fpr,
            "esp32_fan_rejection_acc": 1.0 - mean_fan_fpr,
        }
        cv_rows.append(row)
        print(
            f"  {mname:25s} | CV Acc: {row['cv_accuracy_mean']:.2%} (+/- {row['cv_accuracy_std']:.2%}) "
            f"| BalAcc: {row['cv_balanced_acc']:.2%} | AUC: {row['cv_roc_auc']:.4f} "
            f"| Holdout: {row['holdout_block4_acc']:.2%} | Fan False-Alarm: {mean_fan_fpr:.2%}",
            flush=True,
        )

    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(PROC_DIR / "cv_metrics_v2_benchmark.csv", index=False)

    hold_te_idx = v2_df[v2_df["block"] == 4].index.to_numpy()
    hold_pred_df = df.iloc[hold_te_idx][["session", "window_id", "start_s", "label", "target"]].copy()
    for mname in all_eval_names:
        hold_pred_df[f"prob_{mname}"] = fold_probs[mname][4]
        hold_pred_df[f"pred_{mname}"] = (fold_probs[mname][4] >= 0.5).astype(int)
    hold_pred_df.to_csv(PROC_DIR / "holdout_block4_predictions.csv", index=False)

    # --------------------------------------------------------------------------
    # Train Final Production Checkpoints (EHUNAM Stage-1 -> 100% ESP32-S3 Fine-Tuned)
    # --------------------------------------------------------------------------
    print("\n=== Fine-Tuning Production ESP32-S3 Checkpoints from EHUNAM Backbones ===", flush=True)
    full_v2_idx = v2_df.index.to_numpy()
    full_v2_pack = make_esp32_finetune_pack(
        df, tensors, iq, ts, full_v2_idx, ehunam_pack=ehunam_pack, include_antifan=True, seed=2026
    )

    manifest = {
        "version": "presence_v3_dl_ehunam_pretrained",
        "training_paradigm": "Direction 1: Multi-Room EHUNAM Self-Supervised & Anti-Machine Pretraining -> ESP32-S3 Fine-Tuning",
        "input_spec": {
            "payload_bytes": 384,
            "subcarriers": 192,
            "channels": ["amp_centered_asinh", "delta_amp_asinh", "cphi_conjugate_disp", "amp_agc_profile"],
            "max_seq_len": DEFAULT_MAX_SEQ_LEN,
            "grid_len": DEFAULT_GRID_LEN,
            "leakage_policy": "Pure 384B CSI only; excludes RSSI, packet_count, and raw unnormalized IAT.",
        },
        "mae_ssl_pretraining": {
            "source": ssl_tag,
            "ssl_windows": int(len(ssl_grids_all)),
            "initial_masked_mse": float(shared_ssl_losses[0]),
            "final_masked_mse": float(shared_ssl_losses[-1]),
        },
        "ehunam_stage1_pretraining": ehunam_summary,
        "anti_fan_control_fpr_without_curriculum": naive_control_fan_fpr,
        "models": {},
    }

    for m_idx, mname in enumerate(MODEL_ORDER):
        pt_name = f"Presence_v3__{mname}.pt"
        pt_path = MODEL_DIR / pt_name
        cv_row = cv_df[cv_df["model"] == mname].iloc[0].to_dict()
        ep_count = 16 if mname != "CfC_ContinuousRNN" else 14
        prod_m = train_single_model(
            mname,
            full_v2_pack,
            epochs=ep_count,
            batch_size=64,
            lr=1.3e-3,
            pretrained_init=stage1_backbones.get(mname),
            seed=700 + m_idx,
        )
        payload = {
            "arch": mname,
            "model_type": prod_m.model_type,
            "pretrained_on": "EHUNAM_4Rooms_AntiMachine",
            "state_dict": prod_m.state_dict(),
            "params": count_parameters(prod_m),
            "classes": [0, 1],
            "class_names": {0: "KHÔNG CÓ NGƯỜI", 1: "CÓ NGƯỜI"},
            "cv_metrics": cv_row,
        }
        torch.save(payload, pt_path)
        print(f"  Saved {pt_path.name} ({count_parameters(prod_m):,d} params)", flush=True)

        manifest["models"][mname] = {
            "pt_file": pt_name,
            "model_type": prod_m.model_type,
            "params": count_parameters(prod_m),
            "pretrained_on": "EHUNAM_4Rooms_AntiMachine",
            "cv_accuracy_mean": cv_row["cv_accuracy_mean"],
            "cv_balanced_acc": cv_row["cv_balanced_acc"],
            "cv_f1": cv_row["cv_f1"],
            "cv_roc_auc": cv_row["cv_roc_auc"],
            "holdout_block4_acc": cv_row["holdout_block4_acc"],
            "holdout_block4_auc": cv_row["holdout_block4_auc"],
            "esp32_fan_false_alarm_rate": cv_row["esp32_fan_false_alarm_rate"],
            "esp32_fan_rejection_acc": cv_row["esp32_fan_rejection_acc"],
        }

    # --------------------------------------------------------------------------
    # BENCHMARK 2: Baseline v1 Node 1 (1,200 Windows, 30-Min Drift) & Cross-Session Transfer
    #              Initialized from Stage-1 EHUNAM Multi-Room Pretrained Backbones!
    # --------------------------------------------------------------------------
    print("\n=== BENCHMARK 2: Baseline v1 Node 1 (1,200 Windows Drift Split) & Cross-Session Transfer (EHUNAM-Pretrained) ===", flush=True)
    v1_n1 = df[df["subset"] == "v1_node1"]
    v1_tr_idx = v1_n1[v1_n1["split"] == "train"].index.to_numpy()
    v1_val_idx = v1_n1[v1_n1["split"] == "validation"].index.to_numpy()
    v1_te_idx = v1_n1[v1_n1["split"] == "test"].index.to_numpy()

    y_v1_val = df.iloc[v1_val_idx]["target"].to_numpy(dtype=np.int64)
    y_v1_te = df.iloc[v1_te_idx]["target"].to_numpy(dtype=np.int64)

    v1_pack = make_esp32_finetune_pack(
        df, tensors, iq, ts, v1_tr_idx, ehunam_pack=ehunam_pack, include_antifan=False, seed=999
    )
    v2_preroll_idx = df[(df["subset"] == "ssl_preroll") & (df["session"].str.contains("20261014"))].index.to_numpy()
    y_v2_all = df.iloc[full_v2_idx]["target"].to_numpy(dtype=np.int64)

    v1_rows = []
    v1_val_probs_list, v1_te_probs_list, xfer_probs_list = [], [], []

    for m_idx, mname in enumerate(MODEL_ORDER):
        ep_count = 16 if mname != "CfC_ContinuousRNN" else 14
        m_v1 = train_single_model(
            mname,
            v1_pack,
            epochs=ep_count,
            batch_size=64,
            lr=1.3e-3,
            pretrained_init=stage1_backbones.get(mname),
            seed=1200 + m_idx,
        )
        p_val = predict_probs(m_v1, tensors, v1_val_idx)
        p_te = predict_probs(m_v1, tensors, v1_te_idx)
        v1_val_probs_list.append(p_val)
        v1_te_probs_list.append(p_te)

        val_m = compute_metrics(y_v1_val, p_val)
        te_m = compute_metrics(y_v1_te, p_te)

        m_xfer = copy.deepcopy(m_v1)
        if len(v2_preroll_idx) >= 5:
            fit_model_normalization(
                m_xfer,
                torch.from_numpy(tensors["x_seq"][v2_preroll_idx].astype(np.float32)),
                torch.from_numpy(tensors["mask"][v2_preroll_idx].astype(np.float32)),
                torch.from_numpy(tensors["x_grid"][v2_preroll_idx].astype(np.float32)),
            )
        p_xfer = predict_probs(m_xfer, tensors, full_v2_idx)
        xfer_probs_list.append(p_xfer)
        xfer_m = compute_metrics(y_v2_all, p_xfer)

        row = {
            "model": mname,
            "v1_val_acc": val_m["accuracy"],
            "v1_val_auc": val_m["roc_auc"],
            "v1_test_acc": te_m["accuracy"],
            "v1_test_bacc": te_m["balanced_acc"],
            "v1_test_f1": te_m["f1"],
            "v1_test_auc": te_m["roc_auc"],
            "cross_session_v1_to_v2_bacc": xfer_m["balanced_acc"],
            "cross_session_v1_to_v2_auc": xfer_m["roc_auc"],
        }
        v1_rows.append(row)
        print(
            f"  {mname:25s} | v1 Val: {val_m['accuracy']:.2%} | v1 Test: {te_m['accuracy']:.2%} (AUC {te_m['roc_auc']:.4f}) "
            f"| Cross-Session Pi->Laptop BalAcc: {xfer_m['balanced_acc']:.2%} (AUC {xfer_m['roc_auc']:.4f})",
            flush=True,
        )

    ens_val_m = compute_metrics(y_v1_val, np.mean(v1_val_probs_list, axis=0))
    ens_te_m = compute_metrics(y_v1_te, np.mean(v1_te_probs_list, axis=0))
    ens_xf_m = compute_metrics(y_v2_all, np.mean(xfer_probs_list, axis=0))
    v1_rows.append({
        "model": "Presence_v3_DL_Ensemble",
        "v1_val_acc": ens_val_m["accuracy"],
        "v1_val_auc": ens_val_m["roc_auc"],
        "v1_test_acc": ens_te_m["accuracy"],
        "v1_test_bacc": ens_te_m["balanced_acc"],
        "v1_test_f1": ens_te_m["f1"],
        "v1_test_auc": ens_te_m["roc_auc"],
        "cross_session_v1_to_v2_bacc": ens_xf_m["balanced_acc"],
        "cross_session_v1_to_v2_auc": ens_xf_m["roc_auc"],
    })
    print(
        f"  {'Presence_v3_DL_Ensemble':25s} | v1 Val: {ens_val_m['accuracy']:.2%} | v1 Test: {ens_te_m['accuracy']:.2%} (AUC {ens_te_m['roc_auc']:.4f}) "
        f"| Cross-Session Pi->Laptop BalAcc: {ens_xf_m['balanced_acc']:.2%} (AUC {ens_xf_m['roc_auc']:.4f})",
        flush=True,
    )

    pd.DataFrame(v1_rows).to_csv(PROC_DIR / "v1_and_cross_session_metrics.csv", index=False)

    torch.save(
        {
            "holdout_state_dicts": {k: v.state_dict() for k, v in holdout_models.items()},
            "mae_ssl_curve_block4": shared_ssl_losses,
            "prod_ssl_losses": shared_ssl_losses,
        },
        PROC_DIR / "holdout_block4_models.pt",
    )
    if prog_path.exists():
        prog_path.unlink()
    (MODEL_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDirection 1 (EHUNAM Pretrain + Anti-Machine -> ESP32-S3 Fine-Tune) completed in {time.perf_counter() - t_start:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
