"""Export all 5 Presence v3 Deep Learning models to ONNX, verify numerical parity,
benchmark single-thread CPU latency & OOD detection AUROC, and generate summary plots.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from csi_tensor_v3 import DEFAULT_GRID_LEN, DEFAULT_MAX_SEQ_LEN
from dl_models_v3 import DeepSVDD_VAE_OOD, MODEL_REGISTRY
from train_presence_v3_dl import MODEL_DIR, MODEL_ORDER, PLOT_DIR, PROC_DIR, ROOT, load_all_tensors


class DeepSVDDOnnxWrapper(nn.Module):
    """Exports both classification logits and principled DeepSVDD+VAE OOD score."""

    def __init__(self, base: DeepSVDD_VAE_OOD):
        super().__init__()
        self.base = base

    def forward(self, x_grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        det = self.base.forward_details(x_grid)
        return det["logits"], det["ood_score"]


def export_onnx_model(mname: str, model: nn.Module, onnx_path: Path) -> None:
    model.eval()
    if model.model_type == "seq":
        dummy = (
            torch.randn(1, 4, DEFAULT_MAX_SEQ_LEN, 192),
            torch.ones(1, DEFAULT_MAX_SEQ_LEN),
            torch.ones(1, DEFAULT_MAX_SEQ_LEN),
        )
        in_names = ["x_seq", "dt_rel", "mask"]
        out_names = ["logits"]
        dyn_axes = {k: {0: "batch"} for k in in_names + out_names}
        target_mod = model
    else:
        dummy = (torch.randn(1, 4, DEFAULT_GRID_LEN, 192),)
        in_names = ["x_grid"]
        if isinstance(model, DeepSVDD_VAE_OOD):
            target_mod = DeepSVDDOnnxWrapper(model)
            target_mod.eval()
            out_names = ["logits", "ood_score"]
        else:
            target_mod = model
            out_names = ["logits"]
        dyn_axes = {k: {0: "batch"} for k in in_names + out_names}

    try:
        torch.onnx.export(
            target_mod,
            dummy,
            str(onnx_path),
            input_names=in_names,
            output_names=out_names,
            dynamic_axes=dyn_axes,
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
    except TypeError:
        torch.onnx.export(
            target_mod,
            dummy,
            str(onnx_path),
            input_names=in_names,
            output_names=out_names,
            dynamic_axes=dyn_axes,
            opset_version=17,
            do_constant_folding=True,
        )
    onnx.checker.check_model(onnx.load(str(onnx_path)))


def make_ood_test_suite(
    id_grids: np.ndarray,
    id_seqs: np.ndarray,
    id_dts: np.ndarray,
    id_masks: np.ndarray,
    burst_grids: np.ndarray,
    burst_seqs: np.ndarray,
    burst_dts: np.ndarray,
    burst_masks: np.ndarray,
    seed: int = 42,
) -> dict[str, dict[str, np.ndarray]]:
    """Construct 4 realistic RF/hardware OOD & fault regimes against clean ID holdout windows."""
    rng = np.random.default_rng(seed)
    n_sub = min(40, len(id_grids))
    idx = rng.choice(len(id_grids), size=n_sub, replace=False)

    suites = {}
    if len(burst_grids) > 0:
        suites["Real_Hardware_Burst_Unknown"] = {
            "x_grid": burst_grids.astype(np.float32),
            "x_seq": burst_seqs.astype(np.float32),
            "dt_rel": burst_dts.astype(np.float32),
            "mask": burst_masks.astype(np.float32),
        }

    # Fault 1: Dead/stuck OFDM subcarriers + DC step glitch
    g_dead = id_grids[idx].astype(np.float32).copy()
    s_dead = id_seqs[idx].astype(np.float32).copy()
    g_dead[:, :, :, 48:144] = 0.0
    g_dead[:, 3, :, :48] = 3.5
    s_dead[:, :, :, 48:144] = 0.0
    s_dead[:, 3, :, :48] = 3.5
    suites["Dead_Subcarrier_Fault"] = {
        "x_grid": g_dead,
        "x_seq": s_dead,
        "dt_rel": id_dts[idx].astype(np.float32),
        "mask": id_masks[idx].astype(np.float32),
    }

    # Fault 2: Broadband RF impulse interference burst
    g_imp = id_grids[idx].astype(np.float32).copy()
    s_imp = id_seqs[idx].astype(np.float32).copy()
    spikes_g = rng.standard_normal(g_imp.shape).astype(np.float32) * 3.2
    spikes_s = rng.standard_normal(s_imp.shape).astype(np.float32) * 3.2
    suites["RF_Impulse_Interference"] = {
        "x_grid": g_imp + spikes_g,
        "x_seq": (s_imp + spikes_s) * id_masks[idx][:, None, :, None],
        "dt_rel": id_dts[idx].astype(np.float32),
        "mask": id_masks[idx].astype(np.float32),
    }

    # Fault 3: Corrupted subcarrier framing / phase scramble
    perm = rng.permutation(192)
    g_scr = id_grids[idx].astype(np.float32)[:, :, :, perm].copy()
    s_scr = id_seqs[idx].astype(np.float32)[:, :, :, perm].copy()
    g_scr[:, 2, :, :] = rng.uniform(1.8, 3.8, size=g_scr[:, 2, :, :].shape).astype(np.float32)
    s_scr[:, 2, :, :] = rng.uniform(1.8, 3.8, size=s_scr[:, 2, :, :].shape).astype(np.float32)
    suites["Subcarrier_Phase_Corruption"] = {
        "x_grid": g_scr,
        "x_seq": s_scr * id_masks[idx][:, None, :, None],
        "dt_rel": id_dts[idx].astype(np.float32),
        "mask": id_masks[idx].astype(np.float32),
    }
    return suites


@torch.no_grad()
def score_ood_for_model(model: nn.Module, pack: dict[str, np.ndarray]) -> np.ndarray:
    """Return anomaly/OOD score (higher = more out-of-distribution)."""
    model.eval()
    if isinstance(model, DeepSVDD_VAE_OOD):
        xg = torch.from_numpy(pack["x_grid"].astype(np.float32))
        return model.forward_details(xg)["ood_score"].cpu().numpy()
    if model.model_type == "seq":
        logits = model(
            torch.from_numpy(pack["x_seq"].astype(np.float32)),
            torch.from_numpy(pack["dt_rel"].astype(np.float32)),
            torch.from_numpy(pack["mask"].astype(np.float32)),
        )
    else:
        logits = model(torch.from_numpy(pack["x_grid"].astype(np.float32)))
    # Negative max softmax probability (1 - confidence) as standard classifier OOD baseline
    probs = torch.softmax(logits, dim=-1)
    return (1.0 - probs.max(dim=-1).values).cpu().numpy()


def generate_plots(
    cv_v3: pd.DataFrame,
    v1_df: pd.DataFrame,
    bench_df: pd.DataFrame,
    hold_preds: pd.DataFrame,
    mae_ssl_losses: list[float],
    svdd_id_scores: np.ndarray,
    svdd_ood_scores: dict[str, np.ndarray],
) -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Presence v2 5-Block CV Comparison (v2 Baselines vs 5 v3 DL Models + Ensemble)
    fig, ax = plt.subplots(figsize=(11.5, 5.5))
    labels, accs, baccs, colors = [], [], [], []
    v2_csv = ROOT / "processed" / "presence_v2" / "cv_metrics.csv"
    if v2_csv.exists():
        v2_m = pd.read_csv(v2_csv)
        for fset, mname, tag in [
            ("CSI_Base", "HistGradientBoosting", "v2 Base HGB (4 feat)"),
            ("CSI_Rich", "RandomForest", "v2 Rich RF (18 feat)"),
            ("CSI_Rich", "MLP_NeuralNet", "v2 Rich MLP (18 feat)"),
            ("CSI_Rich", "LightGBM", "v2 Rich LightGBM (18 feat)"),
            ("CSI_Rich", "Voting_Ensemble", "v2 Rich Voting Ens."),
        ]:
            sub = v2_m[(v2_m["feature_set"] == fset) & (v2_m["model"] == mname)]
            if len(sub):
                labels.append(tag)
                accs.append(float(sub.iloc[0]["cv_accuracy_mean"]) * 100)
                baccs.append(float(sub.iloc[0]["cv_balanced_acc"]) * 100)
                colors.append("#94a3b8")

    for row in cv_v3.itertuples():
        short = row.model.replace("_Classifier", "").replace("_ContinuousRNN", "").replace("Presence_v3_", "v3 ")
        labels.append(f"DL: {short}")
        accs.append(row.cv_accuracy_mean * 100)
        baccs.append(row.cv_balanced_acc * 100)
        colors.append("#0f766e" if "Ensemble" not in row.model else "#1d4ed8")

    y_pos = np.arange(len(labels))
    ax.barh(y_pos - 0.17, accs, height=0.34, color=colors, alpha=0.92, label="5-Block CV Accuracy (%)")
    ax.barh(y_pos + 0.17, baccs, height=0.34, color="#f59e0b", alpha=0.80, label="5-Block CV Balanced Acc (%)")
    for i, (a, b) in enumerate(zip(accs, baccs)):
        ax.text(max(a, b) + 0.4, i, f"{a:.1f}% / {b:.1f}%", va="center", fontsize=8.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.set_xlim(65, 105)
    ax.set_xlabel("Percentage (%)")
    ax.set_title("Presence v2 Benchmark (5-Block Temporal CV, Pure 384B CSI — No RSSI/IAT Leakage)")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "v2_5block_cv_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Temporal Holdout Block-4 ROC Curves + Best DL Confusion Matrix
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    y_true = hold_preds["target"].to_numpy()
    for mname in MODEL_ORDER + ["Presence_v3_DL_Ensemble"]:
        probs = hold_preds[f"prob_{mname}"].to_numpy()
        fpr, tpr, _ = roc_curve(y_true, probs)
        auc = roc_auc_score(y_true, probs)
        lw = 2.4 if "Ensemble" in mname else 1.5
        axes[0].plot(fpr, tpr, linewidth=lw, label=f"{mname} (AUC={auc:.4f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set_title("ROC Curves — Temporal Holdout (Block 5 / Index 4)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8.5, loc="lower right")
    axes[0].grid(alpha=0.25)

    ens_pred = hold_preds["pred_Presence_v3_DL_Ensemble"].to_numpy()
    cm = confusion_matrix(y_true, ens_pred, labels=[0, 1])
    im = axes[1].imshow(cm, cmap="Blues", alpha=0.85)
    for i in range(2):
        for j in range(2):
            axes[1].text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14, fontweight="bold")
    axes[1].set_xticks([0, 1])
    axes[1].set_yticks([0, 1])
    axes[1].set_xticklabels(["EMPTY", "OCCUPIED"])
    axes[1].set_yticklabels(["EMPTY", "OCCUPIED"])
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("True Label")
    axes[1].set_title("Holdout Confusion Matrix (Presence_v3_DL_Ensemble)")
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "holdout_roc_and_confusion.png", dpi=150)
    plt.close(fig)

    # 3. Hard 30-Min Temporal Drift (v1 Node 1) & Cross-Session Pi -> Laptop Transfer
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    x_idx = np.arange(len(v1_df))
    w = 0.36
    ax.bar(x_idx - w / 2, v1_df["v1_test_acc"] * 100, width=w, color="#0284c7", label="v1 Node 1 Test Acc (1440–1800s Drift)")
    ax.bar(x_idx + w / 2, v1_df["cross_session_v1_to_v2_bacc"] * 100, width=w, color="#10b981", label="Cross-Session Pi v1 -> Laptop v2 BalAcc")
    for i, r in enumerate(v1_df.itertuples()):
        ax.text(i - w / 2, r.v1_test_acc * 100 + 0.8, f"{r.v1_test_acc*100:.1f}%", ha="center", fontsize=8)
        ax.text(i + w / 2, r.cross_session_v1_to_v2_bacc * 100 + 0.8, f"{r.cross_session_v1_to_v2_bacc*100:.1f}%", ha="center", fontsize=8)
    ax.set_xticks(x_idx)
    ax.set_xticklabels([m.replace("_", "\n") for m in v1_df["model"]], fontsize=8.5)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Accuracy / Balanced Accuracy (%)")
    ax.set_title("Temporal Drift Resilience (Baseline v1 Node 1) & Cross-Session Transfer (v1 -> v2)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "v1_drift_and_cross_session.png", dpi=150)
    plt.close(fig)

    # 4. CSI-MAE SSL Convergence, DeepSVDD OOD Score Separation & Single-Thread ONNX Latency
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].plot(np.arange(1, len(mae_ssl_losses) + 1), mae_ssl_losses, marker="o", markersize=3.5, color="#7c3aed")
    axes[0].set_title("CSI-MAE Foundation Pretraining")
    axes[0].set_xlabel("Epoch (7,049 EHUNAM + ESP32 Windows, 50% Mask)")
    axes[0].set_ylabel("Masked Patch MSE")
    axes[0].grid(alpha=0.25)

    axes[1].hist(np.log1p(svdd_id_scores), bins=18, alpha=0.75, label="In-Dist (Holdout)", color="#0ea5e9", density=True)
    all_ood_cat = np.concatenate(list(svdd_ood_scores.values()))
    axes[1].hist(np.log1p(all_ood_cat), bins=22, alpha=0.65, label="OOD / RF Faults", color="#ef4444", density=True)
    axes[1].set_title("DeepSVDD_VAE_OOD Anomaly Separation")
    axes[1].set_xlabel("log(1 + DeepSVDD_VAE OOD Score)")
    axes[1].set_ylabel("Density")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    bx = np.arange(len(bench_df))
    axes[2].bar(bx - 0.17, bench_df["pytorch_cpu_ms"], width=0.34, label="PyTorch CPU (1 thread)", color="#64748b")
    axes[2].bar(bx + 0.17, bench_df["onnx_cpu_ms"], width=0.34, label="ONNX Runtime (1 thread)", color="#ea580c")
    axes[2].set_xticks(bx)
    axes[2].set_xticklabels([m[:10] for m in bench_df["model"]], rotation=20, fontsize=8.5)
    axes[2].set_ylabel("Latency per 3s Window (ms)")
    axes[2].set_title("Single-Thread CPU Latency")
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(PLOT_DIR / "mae_ssl_and_ood_latency.png", dpi=150)
    plt.close(fig)

    # 5. EHUNAM 4-Room Stage-1 Pretraining & ESP32-S3 Anti-Machine/Fan False-Alarm Suppression
    eh_csv = PROC_DIR / "ehunam_pretrain_metrics.csv"
    if eh_csv.exists() and "esp32_fan_rejection_acc" in cv_v3.columns:
        eh_m = pd.read_csv(eh_csv)
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

        x1 = np.arange(len(eh_m))
        axes[0].bar(x1 - 0.17, eh_m["ehunam_val_acc"] * 100, width=0.34, color="#0284c7", label="EHUNAM 4-Room Val Acc (%)")
        axes[0].bar(x1 + 0.17, eh_m["ehunam_fan_reject_acc"] * 100, width=0.34, color="#10b981", label="Stage-1 Fan/Machine Reject (%)")
        for i, r in enumerate(eh_m.itertuples()):
            axes[0].text(i - 0.17, r.ehunam_val_acc * 100 + 0.8, f"{r.ehunam_val_acc*100:.1f}%", ha="center", fontsize=8)
            axes[0].text(i + 0.17, r.ehunam_fan_reject_acc * 100 + 0.8, f"{r.ehunam_fan_reject_acc*100:.1f}%", ha="center", fontsize=8)
        axes[0].set_xticks(x1)
        axes[0].set_xticklabels([m.replace("_", "\n") for m in eh_m["model"]], fontsize=8.5)
        axes[0].set_ylim(0, 114)
        axes[0].set_ylabel("Percentage (%)")
        axes[0].set_title("Stage 1: EHUNAM 4-Room Pretraining & Fan Rejection")
        axes[0].legend(loc="lower right", fontsize=8.5)
        axes[0].grid(axis="y", alpha=0.25)

        mf = json.loads((MODEL_DIR / "manifest.json").read_text(encoding="utf-8"))
        ctrl_fpr = mf.get("anti_fan_control_fpr_without_curriculum")
        names_f, fprs_f, cols_f = [], [], []
        if ctrl_fpr is not None:
            names_f.append("Scratch\n(No Anti-Fan)")
            fprs_f.append(float(ctrl_fpr) * 100)
            cols_f.append("#ef4444")
        for r in cv_v3.itertuples():
            names_f.append(r.model.replace("Presence_v3_", "").replace("_", "\n"))
            fprs_f.append(float(r.esp32_fan_false_alarm_rate) * 100)
            cols_f.append("#0f766e" if "Ensemble" not in r.model else "#1d4ed8")
        x2 = np.arange(len(names_f))
        axes[1].bar(x2, fprs_f, width=0.52, color=cols_f, alpha=0.9)
        for i, v in enumerate(fprs_f):
            axes[1].text(i, v + 1.2, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
        axes[1].set_xticks(x2)
        axes[1].set_xticklabels(names_f, fontsize=8)
        axes[1].set_ylim(0, max(max(fprs_f, default=20.0) + 15.0, 25.0))
        axes[1].set_ylabel("False-Alarm Rate on Empty Room + Fan (%)")
        axes[1].set_title("Stage 2: ESP32-S3 Fan/Machine False-Alarm Rate (Lower is Better)")
        axes[1].grid(axis="y", alpha=0.25)

        fig.tight_layout()
        fig.savefig(PLOT_DIR / "ehunam_pretrain_and_antifan.png", dpi=150)
        plt.close(fig)


def main() -> None:
    torch.set_num_threads(1)
    df, tensors, _, _ = load_all_tensors()
    manifest_path = MODEL_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    v2_df = df[df["subset"] == "v2_node1"]
    hold_idx = v2_df[v2_df["block"] == 4].index.to_numpy()
    burst_idx = df[df["subset"] == "ood_burst"].index.to_numpy()

    id_pack = {k: tensors[k][hold_idx].astype(np.float32) for k in ("x_grid", "x_seq", "dt_rel", "mask")}
    ood_suites = make_ood_test_suite(
        id_pack["x_grid"],
        id_pack["x_seq"],
        id_pack["dt_rel"],
        id_pack["mask"],
        tensors["x_grid"][burst_idx],
        tensors["x_seq"][burst_idx],
        tensors["dt_rel"][burst_idx],
        tensors["mask"][burst_idx],
    )

    holdout_ckpt = torch.load(PROC_DIR / "holdout_block4_models.pt", map_location="cpu", weights_only=False)
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1

    bench_rows = []
    svdd_id_scores = np.zeros(len(hold_idx))
    svdd_ood_scores: dict[str, np.ndarray] = {}

    print("=== Exporting ONNX Models, Verifying Parity, Latency & OOD AUROC ===", flush=True)
    for mname in MODEL_ORDER:
        pt_path = MODEL_DIR / f"Presence_v3__{mname}.pt"
        bundle = torch.load(pt_path, map_location="cpu", weights_only=False)
        prod_model = MODEL_REGISTRY[mname]()
        prod_model.load_state_dict(bundle["state_dict"])
        prod_model.eval()

        onnx_name = f"Presence_v3__{mname}.onnx"
        onnx_path = MODEL_DIR / onnx_name
        export_onnx_model(mname, prod_model, onnx_path)

        ort_sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

        in_set = {inp.name for inp in ort_sess.get_inputs()}

        # Verify numerical parity across 32 real windows
        sample_sl = hold_idx[:32]
        with torch.no_grad():
            if prod_model.model_type == "seq":
                xs = tensors["x_seq"][sample_sl].astype(np.float32)
                dt = tensors["dt_rel"][sample_sl].astype(np.float32)
                ms = tensors["mask"][sample_sl].astype(np.float32)
                t_logits = prod_model(torch.from_numpy(xs), torch.from_numpy(dt), torch.from_numpy(ms)).numpy()
                feed = {k: v for k, v in {"x_seq": xs, "dt_rel": dt, "mask": ms}.items() if k in in_set}
                o_logits = ort_sess.run(["logits"], feed)[0]
            else:
                xg = tensors["x_grid"][sample_sl].astype(np.float32)
                t_logits = prod_model(torch.from_numpy(xg)).numpy()
                o_logits = ort_sess.run(["logits"], {"x_grid": xg})[0]

        t_prob = 1.0 / (1.0 + np.exp(-(t_logits[:, 1] - t_logits[:, 0])))
        o_prob = 1.0 / (1.0 + np.exp(-(o_logits[:, 1] - o_logits[:, 0])))
        max_diff = float(np.max(np.abs(t_prob - o_prob)))
        if max_diff > 1e-3:
            raise AssertionError(f"ONNX parity error for {mname}: max_diff={max_diff}")

        # Single-window single-thread CPU latency (150 timed runs after 15 warmup runs)
        if prod_model.model_type == "seq":
            xs1 = tensors["x_seq"][hold_idx[0:1]].astype(np.float32)
            dt1 = tensors["dt_rel"][hold_idx[0:1]].astype(np.float32)
            ms1 = tensors["mask"][hold_idx[0:1]].astype(np.float32)
            feed1 = {k: v for k, v in {"x_seq": xs1, "dt_rel": dt1, "mask": ms1}.items() if k in in_set}
            tx1, td1, tm1 = torch.from_numpy(xs1), torch.from_numpy(dt1), torch.from_numpy(ms1)
            for _ in range(15):
                prod_model(tx1, td1, tm1)
                ort_sess.run(["logits"], feed1)
            t0 = time.perf_counter()
            for _ in range(150):
                with torch.no_grad():
                    prod_model(tx1, td1, tm1)
            pt_ms = (time.perf_counter() - t0) / 150 * 1000.0
            t0 = time.perf_counter()
            for _ in range(150):
                ort_sess.run(["logits"], feed1)
            ort_ms = (time.perf_counter() - t0) / 150 * 1000.0
        else:
            xg1 = tensors["x_grid"][hold_idx[0:1]].astype(np.float32)
            txg1 = torch.from_numpy(xg1)
            for _ in range(15):
                prod_model(txg1)
                ort_sess.run(["logits"], {"x_grid": xg1})
            t0 = time.perf_counter()
            for _ in range(150):
                with torch.no_grad():
                    prod_model(txg1)
            pt_ms = (time.perf_counter() - t0) / 150 * 1000.0
            t0 = time.perf_counter()
            for _ in range(150):
                ort_sess.run(["logits"], {"x_grid": xg1})
            ort_ms = (time.perf_counter() - t0) / 150 * 1000.0

        # Evaluate OOD detection strictly using the Block-4 Holdout-excluded model!
        hold_m = MODEL_REGISTRY[mname]()
        hold_m.load_state_dict(holdout_ckpt["holdout_state_dicts"][mname])
        hold_m.eval()

        id_scores = score_ood_for_model(hold_m, id_pack)
        suite_aucs = {}
        all_ood = []
        for s_name, s_pack in ood_suites.items():
            o_sc = score_ood_for_model(hold_m, s_pack)
            all_ood.append(o_sc)
            y_ood = np.concatenate([np.zeros(len(id_scores)), np.ones(len(o_sc))])
            sc_cat = np.concatenate([id_scores, o_sc])
            suite_aucs[s_name] = float(roc_auc_score(y_ood, sc_cat))
            if mname == "DeepSVDD_VAE_OOD":
                svdd_ood_scores[s_name] = o_sc

        if mname == "DeepSVDD_VAE_OOD":
            svdd_id_scores = id_scores

        cat_ood = np.concatenate(all_ood)
        overall_ood_auc = float(
            roc_auc_score(
                np.concatenate([np.zeros(len(id_scores)), np.ones(len(cat_ood))]),
                np.concatenate([id_scores, cat_ood]),
            )
        )

        row = {
            "model": mname,
            "onnx_file": onnx_name,
            "onnx_size_kb": round(onnx_path.stat().st_size / 1024.0, 1),
            "onnx_max_prob_diff": max_diff,
            "pytorch_cpu_ms": round(pt_ms, 3),
            "onnx_cpu_ms": round(ort_ms, 3),
            "ood_auroc_overall": overall_ood_auc,
            **{f"ood_auroc_{k}": v for k, v in suite_aucs.items()},
        }
        bench_rows.append(row)
        manifest["models"][mname].update({
            "onnx_file": onnx_name,
            "onnx_size_kb": row["onnx_size_kb"],
            "onnx_max_prob_diff": max_diff,
            "pytorch_cpu_ms": row["pytorch_cpu_ms"],
            "onnx_cpu_ms": row["onnx_cpu_ms"],
            "ood_auroc_overall": round(overall_ood_auc, 4),
        })
        if isinstance(prod_model, DeepSVDD_VAE_OOD):
            manifest["models"][mname]["ood_threshold"] = float(prod_model.ood_threshold.item())

        print(
            f"  {mname:22s} | ONNX: {row['onnx_size_kb']:6.1f} KB (diff={max_diff:.2e}) "
            f"| Torch: {pt_ms:5.2f} ms | ORT: {ort_ms:5.2f} ms | OOD AUROC: {overall_ood_auc:.4f}",
            flush=True,
        )

    bench_df = pd.DataFrame(bench_rows)
    bench_df.to_csv(PROC_DIR / "ood_and_latency_metrics.csv", index=False)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    cv_v3 = pd.read_csv(PROC_DIR / "cv_metrics_v2_benchmark.csv")
    v1_df = pd.read_csv(PROC_DIR / "v1_and_cross_session_metrics.csv")
    hold_preds = pd.read_csv(PROC_DIR / "holdout_block4_predictions.csv")
    generate_plots(
        cv_v3=cv_v3,
        v1_df=v1_df,
        bench_df=bench_df,
        hold_preds=hold_preds,
        mae_ssl_losses=holdout_ckpt.get("prod_ssl_losses", []),
        svdd_id_scores=svdd_id_scores,
        svdd_ood_scores=svdd_ood_scores,
    )
    print(f"Saved evaluation plots to {PLOT_DIR}", flush=True)


if __name__ == "__main__":
    main()
