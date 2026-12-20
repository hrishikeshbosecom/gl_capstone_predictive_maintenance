"""Evaluation helpers: metrics, decision-threshold tuning, cost analysis and plots."""
import matplotlib

matplotlib.use("Agg")  # headless: CI runners have no display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

import config


def classification_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    """Threshold-dependent and threshold-free metrics, positive class = 1 (faulty)."""
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba) if len(np.unique(proba)) > 1 else 0.5,
        "pr_auc": average_precision_score(y_true, proba),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "cost_per_engine": expected_cost(fn, fp) / len(y_true),
    }


def expected_cost(fn: int, fp: int) -> float:
    return fn * config.COST_FALSE_NEGATIVE + fp * config.COST_FALSE_POSITIVE


def threshold_sweep(y_true, proba, low: float = 0.05, high: float = 0.95) -> pd.DataFrame:
    """Recall, precision, cost and break-even cost ratio at every cut-off."""
    rows = []
    for t in np.arange(low, high + 1e-9, 0.01):
        pred = (proba >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        rows.append({
            "threshold": round(t, 2), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "recall": tp / (tp + fn),
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "cost": expected_cost(fn, fp),
            # Model beats "inspect every engine" only if FN cost / FP cost < TN / FN
            "break_even_cost_ratio": tn / fn if fn else np.inf,
        })
    return pd.DataFrame(rows)


def tune_threshold(y_true, proba) -> tuple[float, pd.DataFrame]:
    """Highest-precision threshold that still meets config.TARGET_RECALL.

    Should be run on out-of-fold training predictions, never on the test set.
    """
    sweep = threshold_sweep(y_true, proba)
    eligible = sweep[sweep["recall"] >= config.TARGET_RECALL]
    best = eligible.sort_values(["precision", "threshold"], ascending=False).iloc[0]
    return float(best["threshold"]), sweep


# ---------------------------------------------------------------- plots
def _save(fig, name):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_confusion(y_true, proba, threshold, model_name):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, t, title in [(axes[0], 0.5, "Default threshold 0.50"),
                         (axes[1], threshold, f"Tuned threshold {threshold:.2f} (recall target {config.TARGET_RECALL:.0%})")]:
        ConfusionMatrixDisplay.from_predictions(
            y_true, (proba >= t).astype(int), display_labels=["Normal (0)", "Faulty (1)"],
            cmap="Blues", ax=ax, colorbar=False)
        ax.set_title(title)
    fig.suptitle(f"Test-set confusion matrices - {model_name}")
    return _save(fig, "confusion_matrix.png")


def plot_roc_pr(y_true, probas: dict):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, p in probas.items():
        RocCurveDisplay.from_predictions(y_true, p, name=name, ax=axes[0])
        PrecisionRecallDisplay.from_predictions(y_true, p, name=name, ax=axes[1])
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="Chance")
    axes[0].set_title("ROC curves (test set)")
    axes[1].axhline(np.mean(y_true), color="k", ls="--", lw=1, label="Always predict faulty")
    axes[1].set_title("Precision-recall curves (test set)")
    for ax in axes:
        ax.legend(fontsize=7, loc="lower right" if ax is axes[0] else "lower left")
    return _save(fig, "roc_pr_curves.png")


def plot_threshold_sweep(sweep: pd.DataFrame, threshold: float):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.plot(sweep["threshold"], sweep["recall"], label="Recall (faulty engines caught)")
    ax.plot(sweep["threshold"], sweep["precision"], label="Precision (alerts that are real)")
    ax.axhline(config.TARGET_RECALL, color="grey", ls=":", lw=1,
               label=f"Recall target {config.TARGET_RECALL:.0%}")
    ax.axvline(threshold, color="red", ls="--", label=f"Chosen threshold {threshold:.2f}")
    ax.set_xlabel("Probability threshold for 'faulty'")
    ax.set_ylabel("Score (out-of-fold, training data)")
    ax.set_ylim(0, 1.02)
    ax.set_title("Decision-threshold selection")
    ax.legend(fontsize=8, loc="lower left")
    return _save(fig, "threshold_tuning.png")


def plot_feature_importance(importances: pd.Series, model_name):
    fig, ax = plt.subplots(figsize=(7, 4))
    imp = importances.sort_values()
    ax.barh([config.FEATURE_LABELS.get(i, i) for i in imp.index], imp.values, color="#3b6ea5")
    ax.set_xlabel("Mean decrease in ROC-AUC when feature is shuffled")
    ax.set_title(f"Permutation feature importance - {model_name}")
    return _save(fig, "feature_importance.png")


def plot_model_comparison(comparison: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 4))
    df = comparison.sort_values("cv_roc_auc")
    ax.barh(df["model"], df["cv_roc_auc"], color="#3b6ea5", label="CV ROC-AUC (train)")
    ax.scatter(df["test_roc_auc"], df["model"], color="#d9822b", zorder=3, label="Test ROC-AUC")
    ax.axvline(0.5, color="k", ls="--", lw=1, label="Chance / dummy")
    ax.set_xlim(0.45, max(0.8, df["test_roc_auc"].max() + 0.05))
    ax.set_xlabel("ROC-AUC")
    ax.set_title("Model comparison after hyperparameter tuning")
    ax.legend(fontsize=8, loc="lower right")
    return _save(fig, "model_comparison.png")
