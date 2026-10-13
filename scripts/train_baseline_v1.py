"""Exploratory same-session temporal holdout. Run: py -3.12 -B scripts/train_baseline_v1.py"""
from __future__ import annotations
import hashlib
import json
import platform
import sys
from pathlib import Path
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix, roc_curve)
import csi_viewer as viewer
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "processed" / "baseline_v1"
MODELS = ROOT / "models" / "baseline_v1"
NOTICE = "Evaluation is same-session temporal holdout, not independent-session validation."
BASE_FEATURES = ["temporal_motion_energy", "mean_temporal_std", "temporal_rms_difference",
                 "csi_mean_amplitude", "mean_rssi", "std_rssi", "median_iat_ms", "packet_count"]
FEATURE_SETS = {"A_CSI_only": BASE_FEATURES[:4], "B_RSSI_only": BASE_FEATURES[4:6],
                "C_CSI_RSSI_timing": BASE_FEATURES}
META = ["label", "target", "window_id", "start_s", "end_s", "split"]


def hashes():
    result = {}
    for session in viewer.SESSIONS.values():
        for path in sorted((ROOT / "raw" / session).rglob("*")):
            if path.is_file():
                with path.open("rb") as handle:
                    result[str(path.relative_to(ROOT))] = hashlib.file_digest(handle, "sha256").hexdigest()
    return result


def feature_columns(dataset, feature_set):
    features = FEATURE_SETS[feature_set]
    if dataset == "Fusion":
        return [f"node{node}_{f}" for node in (1, 2) for f in features]
    return list(features)


def load_datasets():
    nodes = {}
    for node in (1, 2):
        parts = []
        for label, target in (("EMPTY", 0), ("OCCUPIED", 1)):
            path = viewer.source_path(label, node)
            f, _, diag = viewer.analyze_windows(str(path), viewer.fingerprint(path),
                                               viewer.fingerprint(path.parent / "metadata.json"), 3.)
            if diag["invalid"] or diag["metadata_mismatch"] or diag["backwards"]:
                raise ValueError(f"Raw diagnostics need review: {label}, node {node}: {diag}")
            if len(f) != 600 or not np.array_equal(f.start_s, np.arange(0, 1800, 3)):
                raise ValueError("Expected 600 ordered 3-second windows")
            if (f.packet_count < 2).any() or not np.isfinite(f[BASE_FEATURES]).all().all():
                raise ValueError("Insufficient packets/nonfinite features; do not silently drop windows")
            f = f.assign(label=label, target=target,
                         split=np.where(f.window_id < 360, "train",
                                        np.where(f.window_id < 480, "validation", "test")))
            parts.append(f[META + BASE_FEATURES])
        nodes[f"Node{node}"] = pd.concat(parts, ignore_index=True)
    # Both nodes use the SAME metadata label interval; window identity is exact, not nearest-time matching.
    fusion = nodes["Node1"].rename(columns={f: f"node1_{f}" for f in BASE_FEATURES}).merge(
        nodes["Node2"].rename(columns={f: f"node2_{f}" for f in BASE_FEATURES}),
        on=META, how="inner", validate="one_to_one", sort=False)
    if len(fusion) != 1200:
        raise ValueError("Incomplete node alignment")
    nodes["Fusion"] = fusion
    return nodes


def make_models():
    return {
        "LogisticRegression": Pipeline([("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=3000, random_state=42))]),
        "RandomForestClassifier": Pipeline([("model", RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=5, bootstrap=False,
            random_state=42, n_jobs=2))]),
        # Disable internal random validation split and early stopping.
        "HistGradientBoostingClassifier": Pipeline([("model", HistGradientBoostingClassifier(
            max_iter=150, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.,
            early_stopping=False, random_state=42))]),
    }


def evaluate(y, prediction, probability):
    cm = confusion_matrix(y, prediction, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return dict(accuracy=accuracy_score(y, prediction),
                balanced_accuracy=balanced_accuracy_score(y, prediction),
                precision=precision_score(y, prediction, zero_division=0),
                recall=recall_score(y, prediction, zero_division=0),
                f1=f1_score(y, prediction, zero_division=0), roc_auc=roc_auc_score(y, probability),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                confusion_matrix=json.dumps(cm.tolist()))


def save_plots(tag, y, pred, probabilities, test_frame, fitted, columns):
    directory = PROCESSED / "plots"
    cm = confusion_matrix(y, pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues", vmin=0)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["EMPTY", "OCCUPIED"],
           yticklabels=["EMPTY", "OCCUPIED"], xlabel="Predicted", ylabel="True",
           title=tag.replace("__", "\n"))
    fig.tight_layout()
    fig.savefig(directory / f"{tag}__confusion.png", dpi=120)
    plt.close(fig)

    fpr, tpr, _ = roc_curve(y, probabilities)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f"Test AUC={roc_auc_score(y, probabilities):.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.02),
           title=tag.replace("__", "\n"))
    ax.legend()
    fig.tight_layout()
    fig.savefig(directory / f"{tag}__roc.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True, sharey=True)
    for ax, label in zip(axes, ["EMPTY", "OCCUPIED"]):
        mask = test_frame.label.to_numpy() == label
        t = test_frame.start_s.to_numpy()[mask]
        ax.plot(t, probabilities[mask], label="P(OCCUPIED)", linewidth=1)
        ax.step(t, pred[mask], where="post", label="Predicted class", alpha=.55)
        ax.plot(t, y[mask], "--", color="black", label="True label")
        ax.axhline(.5, color="gray", linewidth=.5)
        ax.set(title=label, ylabel="Probability / class", ylim=(-.05, 1.05))
    axes[0].legend(loc="upper left", ncol=3)
    axes[1].set(xlabel="Seconds from labeled interval start (test: 1440–1800 s)", xlim=(1440, 1800))
    fig.suptitle(tag)
    fig.tight_layout()
    fig.savefig(directory / f"{tag}__test_timeline.png", dpi=120)
    plt.close(fig)

    model = fitted.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        weights, title = model.feature_importances_, "Train-fitted impurity importance"
    elif hasattr(model, "coef_"):
        weights, title = model.coef_[0], "Standardized coefficients toward OCCUPIED"
    else:
        return
    pd.DataFrame({"feature": columns, "value": weights, "type": title}).to_csv(
        directory / f"{tag}__importance.csv", index=False)
    order = np.argsort(np.abs(weights))
    fig, ax = plt.subplots(figsize=(9, max(3.5, len(columns) * .32)))
    ax.barh(np.array(columns)[order], weights[order])
    ax.set(title=tag + "\n" + title, xlabel="Not causal importance")
    fig.tight_layout()
    fig.savefig(directory / f"{tag}__importance.png", dpi=120)
    plt.close(fig)


def markdown_table(frame):
    lines = ["| " + " | ".join(frame.columns) + " |", "| " + " | ".join(["---"] * len(frame.columns)) + " |"]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(f"{x:.4f}" if isinstance(x, float) else str(x) for x in row) + " |")
    return "\n".join(lines)


def run():
    for directory in (PROCESSED, MODELS):
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f"Refusing to overwrite existing artifacts: {directory}")
    before = hashes()
    datasets = load_datasets()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    (PROCESSED / "plots").mkdir()
    datasets["Fusion"].to_csv(PROCESSED / "window_features.csv", index=False)
    for dataset, frame in datasets.items():
        frame.to_csv(PROCESSED / f"dataset_{dataset.lower()}.csv", index=False)
    metrics, predictions, audit = [], [], []
    for dataset, frame in datasets.items():
        train = frame.loc[frame.split == "train"]
        ytrain = train.target.to_numpy()
        settings = [(fs, name) for fs in FEATURE_SETS for name in make_models()]
        settings.append(("none", "MajorityClass"))
        for feature_set, name in settings:
            columns = ["packet_count"] if dataset != "Fusion" else ["node1_packet_count"]
            if name == "MajorityClass":
                pipeline = Pipeline([("model", DummyClassifier(strategy="most_frequent"))])
            else:
                columns = feature_columns(dataset, feature_set)
                pipeline = make_models()[name]
            # Explicit whitelist: metadata (label, time, id, split) NEVER reaches estimator/scaler.
            assert not set(columns) & set(META)
            pipeline.fit(train[columns], ytrain)
            if "scaler" in pipeline.named_steps:
                scaler = pipeline.named_steps["scaler"]
                np.testing.assert_allclose(scaler.mean_, train[columns].mean().to_numpy(), rtol=1e-12, atol=1e-12)
                assert scaler.n_samples_seen_ == 720
            tag = f"{dataset}__{feature_set}__{name}"
            artifact = {"pipeline": pipeline, "feature_columns": columns, "dataset": dataset,
                        "feature_set": feature_set, "model": name, "notice": NOTICE,
                        "class_mapping": {0: "EMPTY", 1: "OCCUPIED"},
                        "window_seconds": 3.0, "payload_bytes": 384}
            joblib.dump(artifact, MODELS / f"{tag}.joblib")
            audit.append({"artifact": f"{tag}.joblib", "fit_rows": len(train),
                          "train_window_id_range_per_label": [0, 359], "feature_columns": columns,
                          "scaler_fit_rows": 720 if "scaler" in pipeline.named_steps else None})
            for split in ("train", "validation", "test"):
                part = frame.loc[frame.split == split]
                y = part.target.to_numpy()
                prediction = pipeline.predict(part[columns])
                probabilities = pipeline.predict_proba(part[columns])[:, 1]
                scores = evaluate(y, prediction, probabilities)
                metrics.append(dict(dataset=dataset, feature_set=feature_set, model=name,
                                    split=split, n=len(part), **scores))
                if split == "test":
                    result = part[META].copy().rename(columns={"target": "y_true"})
                    result = result.assign(dataset=dataset, feature_set=feature_set, model=name,
                                           y_pred=prediction, p_occupied=probabilities)
                    predictions.append(result)
                    save_plots(tag, y, prediction, probabilities, part, pipeline, columns)
            print(f"DONE {tag}", flush=True)
    metrics = pd.DataFrame(metrics)
    metrics.to_csv(PROCESSED / "metrics.csv", index=False)
    predictions = pd.concat(predictions, ignore_index=True)
    predictions.to_csv(PROCESSED / "predictions_test.csv", index=False)
    after = hashes()
    if before != after:
        raise RuntimeError("Raw file integrity check failed")
    manifest = {
        "notice": NOTICE, "created_utc": datetime.now(timezone.utc).isoformat(),
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__, "joblib": joblib.__version__},
        "raw_sha256": before, "raw_unchanged": True,
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in [Path(__file__), Path(viewer.__file__)]},
        "feature_sets": FEATURE_SETS, "positive_class": "OCCUPIED",
        "split_seconds": {"train": [0, 1080], "validation": [1080, 1440], "test": [1440, 1800]},
        "split_policy": "Within each label; chronological; [start,end); no shuffle",
        "scaler_policy": "LogisticRegression StandardScaler fitted on 720 train rows only",
        "selection_policy": "Fixed hyperparameters, no tuning, no test-based model selection; no train+val refit",
        "HGB_policy": "early_stopping=False, no internal random validation split",
        "RF_policy": "bootstrap=False, random_state=42; no row resampling",
        "majority_policy": "Train labels balanced; most_frequent tie chooses EMPTY; precision=0 if no positives predicted",
        "fit_audit": audit}
    (MODELS / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    columns = ["dataset", "feature_set", "model", "accuracy", "balanced_accuracy",
               "precision", "recall", "f1", "roc_auc", "confusion_matrix"]
    report = "# Exploratory presence baseline v1\n\n" + NOTICE + "\n\n"
    report += ("Not production validation. One session per label: label and session identity remain confounded. "
               "Nearby windows may be temporally dependent. Features were preselected using earlier exploration of these same sessions, "
               "so the test interval is not a previously untouched research dataset.\n\n"
               "CSI=384B only; labeled 1800s; 3s non-overlap. Each label: train 360 windows (0–1080s), "
               "validation 120 (1080–1440s), test 120 (1440–1800s). No shuffle. "
               "Fusion joins exact matching labeled windows and concatenates the two nodes' feature columns.\n\n"
               "All configurations fixed before this training run; threshold=0.5 where applicable (model predict resolves ties). "
               "No tuning/refit using validation or test. Timing/RSSI may reflect acquisition conditions. "
               "Positive class=OCCUPIED. Confusion matrix rows=true, columns=predicted, order=[EMPTY,OCCUPIED].\n\n"
               "Only LogisticRegression uses StandardScaler, fitted on train. "
               "RF uses 200 trees, depth 8, min leaf 5, bootstrap=False. "
               "HGB uses 150 iterations, 15 leaves, L2=1, early_stopping=False. "
               "All random states=42. Missing/insufficient-packet windows cause failure rather than silent exclusion.\n\n"
               "## Validation metrics\n\n")
    report += markdown_table(metrics.loc[metrics.split == "validation", columns])
    report += "\n\n## Test metrics\n\n" + markdown_table(metrics.loc[metrics.split == "test", columns])
    report += ("\n\n## Artifacts and checks\n\n"
               "window_features.csv is the joined wide table; dataset_node1.csv, dataset_node2.csv, dataset_fusion.csv are separate views. "
               "Metadata columns support auditing only and are excluded by explicit model feature whitelists.\n\n"
               "metrics.csv contains train/validation/test results. predictions_test.csv contains every test prediction. "
               "plots/ has a confusion matrix, ROC curve and test timeline per configuration; RF importance and standardized LR coefficients are included. "
               "HGB and majority models have no native feature importance; none fabricated.\n\n"
               f"30 saved models (27 learned + 3 majority); 90 metric rows; 7200 test predictions. "
               f"SHA-256 unchanged for {len(before)} raw files. models/baseline_v1/manifest.json records feature whitelists, fit audits and versions.\n")
    (PROCESSED / "report.md").write_text(report, encoding="utf-8")
    print("PASS: training complete, raw unchanged. " + NOTICE, flush=True)


if __name__ == "__main__":
    run()

