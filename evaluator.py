import os
import logging

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score,
)

from config import PLOTS_DIR

logger = logging.getLogger(__name__)


def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray, label_preprocessor) -> dict:
    """Run inference, print all metrics, save confusion-matrix plot."""
    os.makedirs(PLOTS_DIR, exist_ok=True)

    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    class_names = label_preprocessor.classes

    accuracy  = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall    = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1        = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    sep = "=" * 60
    print(f"\n{sep}")
    print("MODEL EVALUATION RESULTS")
    print(sep)
    print(f"  Accuracy : {accuracy:.4f}  ({accuracy * 100:.2f}%)")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall   : {recall:.4f}")
    print(f"  F1-Score : {f1:.4f}")
    print("\nPer-class Classification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names, zero_division=0))

    _plot_confusion_matrix(y_test, y_pred, class_names)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "y_pred": y_pred,
        "y_test": y_test,
    }


def plot_training_history(history) -> None:
    """Save accuracy and loss curves from the Keras History object."""
    os.makedirs(PLOTS_DIR, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history.history["accuracy"],     label="Train",      marker="o")
    axes[0].plot(history.history["val_accuracy"], label="Validation", marker="s")
    axes[0].set_title("Model Accuracy", fontsize=13)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(history.history["loss"],     label="Train",      marker="o")
    axes[1].plot(history.history["val_loss"], label="Validation", marker="s")
    axes[1].set_title("Model Loss", fontsize=13)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "training_history.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Training history saved → %s", path)


# ── internal ──────────────────────────────────────────────────────────────────

def _plot_confusion_matrix(y_test, y_pred, class_names) -> None:
    cm = confusion_matrix(y_test, y_pred)
    n = len(class_names)
    fig_size = max(10, n)

    fig, ax = plt.subplots(figsize=(fig_size, max(8, n - 2)))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names, ax=ax,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual",    fontsize=12)
    ax.set_title("Confusion Matrix – Ticket Classification", fontsize=14)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    path = os.path.join(PLOTS_DIR, "confusion_matrix.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Confusion matrix saved → %s", path)
