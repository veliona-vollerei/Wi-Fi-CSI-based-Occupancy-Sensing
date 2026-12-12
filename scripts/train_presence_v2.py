"""Train and validate presence detection v2 models with rigorous temporal CV and holdout testing."""
from __future__ import annotations
import json
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "processed" / "presence_v2" / "dataset_presence_v2.csv"
MODEL_DIR = ROOT / "models" / "presence_v2"
PLOT_DIR = ROOT / "processed" / "presence_v2" / "plots"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_SETS = {
    "CSI_Base": [
        "temporal_motion_energy",
        "temporal_rms_difference",
        "mean_temporal_std",
        "csi_mean_amp",
    ],
    "CSI_Rich": [
        "temporal_motion_energy",
        "temporal_rms_difference",
        "mean_temporal_std",
        "max_sub_std",
        "p90_sub_std",
        "std_of_sub_std",
        "iqr_sub_std",
        "top_sv1",
        "top_sv2",
        "top_sv3",
        "sv_energy_ratio",
        "diff_max",
        "diff_p95",
        "diff_p99",
        "diff_skew",
        "mean_abs_sub_corr",
        "csi_mean_amp",
        "csi_std_amp",
    ],
    "Fusion_Full": [
        "temporal_motion_energy",
        "temporal_rms_difference",
        "mean_temporal_std",
        "max_sub_std",
        "p90_sub_std",
        "std_of_sub_std",
        "iqr_sub_std",
        "top_sv1",
        "top_sv2",
        "top_sv3",
        "sv_energy_ratio",
        "diff_max",
        "diff_p95",
        "diff_p99",
        "diff_skew",
        "mean_abs_sub_corr",
        "csi_mean_amp",
        "csi_std_amp",
        "mean_rssi",
        "std_rssi",
        "median_iat_ms",
        "packet_count",
    ],
}

from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.ensemble import VotingClassifier
from sklearn.preprocessing import RobustScaler

def get_models():
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=150, max_depth=6, min_samples_leaf=3, random_state=42
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=100, max_leaf_nodes=15, min_samples_leaf=10, random_state=42
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=100, max_depth=5, num_leaves=15, min_child_samples=10, random_state=42, verbose=-1
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=100, max_depth=4, learning_rate=0.08, random_state=42, eval_metric="logloss"
        ),
        "MLP_NeuralNet": Pipeline([
            ("scaler", RobustScaler()),
            ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42))
        ]),
        "SVM_RBF": Pipeline([
            ("scaler", RobustScaler()),
            ("clf", SVC(probability=True, C=10.0, random_state=42))
        ]),
        "Voting_Ensemble": VotingClassifier(
            estimators=[
                ("lgb", lgb.LGBMClassifier(n_estimators=100, max_depth=5, num_leaves=15, min_child_samples=10, random_state=42, verbose=-1)),
                ("rf", RandomForestClassifier(n_estimators=100, max_depth=6, min_samples_leaf=3, random_state=42)),
                ("mlp", Pipeline([("scaler", RobustScaler()), ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42))]))
            ],
            voting="soft"
        )
    }

def main():
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded dataset: {len(df)} windows ({df['target'].value_counts().to_dict()})")

    results = []

    # 1. 5-Block Temporal Cross-Validation
    print("\n--- Running 5-Block Temporal Cross-Validation ---")
    for fset_name, fcols in FEATURE_SETS.items():
        for mname, model in get_models().items():
            accs, baccs, f1s, precs, recs, aucs = [], [], [], [], [], []
            for b in range(5):
                train_df = df[df.block != b]
                test_df = df[df.block == b]
                X_tr, y_tr = train_df[fcols], train_df["target"]
                X_te, y_te = test_df[fcols], test_df["target"]

                m = get_models()[mname]
                m.fit(X_tr, y_tr)
                preds = m.predict(X_te)
                probs = m.predict_proba(X_te)[:, 1]

                accs.append(accuracy_score(y_te, preds))
                baccs.append(balanced_accuracy_score(y_te, preds))
                f1s.append(f1_score(y_te, preds, zero_division=0))
                precs.append(precision_score(y_te, preds, zero_division=0))
                recs.append(recall_score(y_te, preds, zero_division=0))
                aucs.append(roc_auc_score(y_te, probs))

            row = {
                "feature_set": fset_name,
                "model": mname,
                "cv_accuracy_mean": float(np.mean(accs)),
                "cv_accuracy_std": float(np.std(accs)),
                "cv_balanced_acc": float(np.mean(baccs)),
                "cv_f1": float(np.mean(f1s)),
                "cv_precision": float(np.mean(precs)),
                "cv_recall": float(np.mean(recs)),
                "cv_roc_auc": float(np.mean(aucs)),
            }
            results.append(row)
            print(
                f"{fset_name:12s} | {mname:20s} | Acc: {row['cv_accuracy_mean']:.2%} (+/- {row['cv_accuracy_std']:.2%}) | F1: {row['cv_f1']:.2%} | AUC: {row['cv_roc_auc']:.4f}"
            )

    # 2. Train final models on entire dataset, with holdout test block (block 4) for detailed diagnostics
    test_block = 4
    train_df = df[df.block != test_block]
    test_df = df[df.block == test_block]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax_roc, ax_cm = axes[0], axes[1]

    # Save best models
    best_configs = [
        ("CSI_Rich", "RandomForest"),
        ("CSI_Rich", "LightGBM"),
        ("CSI_Rich", "MLP_NeuralNet"),
        ("CSI_Rich", "Voting_Ensemble"),
        ("Fusion_Full", "RandomForest"),
        ("Fusion_Full", "XGBoost"),
    ]

    manifest = {"models": {}, "feature_sets": FEATURE_SETS, "dataset": str(DATA_PATH)}

    for fset_name, mname in best_configs:
        fcols = FEATURE_SETS[fset_name]
        m = get_models()[mname]
        
        # Fit on train_df
        m.fit(train_df[fcols], train_df["target"])
        preds_holdout = m.predict(test_df[fcols])
        probs_holdout = m.predict_proba(test_df[fcols])[:, 1]
        
        fpr, tpr, _ = roc_curve(test_df["target"], probs_holdout)
        auc = roc_auc_score(test_df["target"], probs_holdout)
        ax_roc.plot(fpr, tpr, label=f"{fset_name}-{mname} (AUC={auc:.3f})")

        # Now train on 100% of the dataset for production artifact
        prod_model = get_models()[mname]
        prod_model.fit(df[fcols], df["target"])
        artifact_name = f"Presence_v2__{fset_name}__{mname}.joblib"
        artifact_path = MODEL_DIR / artifact_name
        
        payload = {
            "model": prod_model,
            "feature_set": fset_name,
            "feature_columns": fcols,
            "model_name": mname,
            "training_windows": len(df),
            "classes": [0, 1],
            "class_names": {0: "KHÔNG CÓ NGƯỜI (EMPTY)", 1: "CÓ NGƯỜI (OCCUPIED)"},
        }
        joblib.dump(payload, artifact_path)
        manifest["models"][artifact_name] = {
            "feature_set": fset_name,
            "model": mname,
            "path": str(artifact_path),
            "holdout_auc": float(auc),
            "holdout_accuracy": float(accuracy_score(test_df["target"], preds_holdout)),
        }

    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax_roc.set_title("ROC Curves on Temporal Holdout (Block 5)")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.legend()
    ax_roc.grid(alpha=0.3)

    # Plot Confusion Matrix for CSI_Rich RandomForest on holdout
    rf_holdout_preds = manifest["models"]["Presence_v2__CSI_Rich__RandomForest.joblib"]
    m_eval = get_models()["RandomForest"].fit(train_df[FEATURE_SETS["CSI_Rich"]], train_df["target"])
    cm = confusion_matrix(test_df["target"], m_eval.predict(test_df[FEATURE_SETS["CSI_Rich"]]))
    cax = ax_cm.matshow(cm, cmap="Blues", alpha=0.7)
    for i in range(2):
        for j in range(2):
            ax_cm.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14, fontweight="bold")
    ax_cm.set_xticks([0, 1])
    ax_cm.set_yticks([0, 1])
    ax_cm.set_xticklabels(["EMPTY", "OCCUPIED"])
    ax_cm.set_yticklabels(["EMPTY", "OCCUPIED"])
    ax_cm.set_title("Confusion Matrix (CSI_Rich RF on Holdout)")
    ax_cm.set_xlabel("Predicted")
    ax_cm.set_ylabel("Actual")
    fig.colorbar(cax, ax=ax_cm)

    plt.tight_layout()
    plot_path = PLOT_DIR / "evaluation_summary.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Saved evaluation plot to {plot_path}")

    # Feature Importance Plot
    rf_prod = joblib.load(MODEL_DIR / "Presence_v2__CSI_Rich__RandomForest.joblib")["model"]
    importances = rf_prod.feature_importances_
    cols = FEATURE_SETS["CSI_Rich"]
    sorted_idx = np.argsort(importances)

    plt.figure(figsize=(10, 6))
    plt.barh(np.array(cols)[sorted_idx], importances[sorted_idx], color="teal")
    plt.title("Feature Importance - CSI Rich (Random Forest)")
    plt.xlabel("Gini Importance")
    plt.tight_layout()
    fi_plot = PLOT_DIR / "feature_importance_csi_rich.png"
    plt.savefig(fi_plot, dpi=150)
    plt.close()
    print(f"Saved feature importance plot to {fi_plot}")

    # Save manifest and metrics table
    (MODEL_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    df_res = pd.DataFrame(results)
    df_res.to_csv(ROOT / "processed" / "presence_v2" / "cv_metrics.csv", index=False)
    print("\nTraining & validation complete! All models and artifacts saved successfully.")

if __name__ == "__main__":
    main()
