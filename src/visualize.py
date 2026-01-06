from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

CLASS_NAMES = ["healthy", "myopathy", "neuropathy"]

def plot_mean_confusion_matrix(cm_path: Path, out_png: Path):
    cm = np.load(cm_path)
    fig = plt.figure()
    ax = plt.gca()
    im = ax.imshow(cm, interpolation="nearest")
    plt.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(CLASS_NAMES)),
        yticks=np.arange(len(CLASS_NAMES)),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ylabel="True label",
        xlabel="Predicted label",
        title="Mean Confusion Matrix (CV)"
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]:.1f}", ha="center", va="center")

    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)

def plot_learning_curve(history_path: Path, out_png: Path):
    with open(history_path, "r", encoding="utf-8") as f:
        hist = json.load(f)

    train_loss = hist.get("train_loss", [])
    val_f1 = hist.get("val_macro_f1", [])

    fig = plt.figure()
    ax1 = plt.gca()
    ax1.plot(np.arange(1, len(train_loss)+1), train_loss)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Train loss")

    ax2 = ax1.twinx()
    ax2.plot(np.arange(1, len(val_f1)+1), val_f1)
    ax2.set_ylabel("Val macro-F1")

    plt.title("Learning Curve (one fold)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)

def summarize_folds(models_dir: Path):
    fold_dirs = sorted([p for p in models_dir.glob("fold_*") if p.is_dir()])
    macro_f1s = []
    accs = []
    for fd in fold_dirs:
        rp = fd / "report.json"
        if not rp.exists():
            continue
        with open(rp, "r", encoding="utf-8") as f:
            r = json.load(f)
        macro_f1s.append(r["macro avg"]["f1-score"])
        accs.append(r["accuracy"])
    return fold_dirs, macro_f1s, accs

def plot_fold_scores(macro_f1s, accs, out_png: Path):
    x = np.arange(1, len(macro_f1s)+1)
    fig = plt.figure()
    ax = plt.gca()
    ax.plot(x, macro_f1s, marker="o", label="Macro-F1")
    ax.plot(x, accs, marker="o", label="Accuracy")
    ax.set_xlabel("Fold")
    ax.set_ylabel("Score")
    ax.set_title("CV Fold Scores")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)

def main():
    root = Path(__file__).resolve().parents[1]
    reports_dir = root / "outputs" / "reports"
    models_dir = root / "outputs" / "models"
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1) Mean confusion matrix
    cm_path = reports_dir / "mean_confusion_matrix.npy"
    if cm_path.exists():
        plot_mean_confusion_matrix(cm_path, reports_dir / "mean_confusion_matrix.png")

    # 2) Learning curve (lấy fold_1 làm ví dụ)
    fold1_hist = models_dir / "fold_1" / "history.json"
    if fold1_hist.exists():
        plot_learning_curve(fold1_hist, reports_dir / "learning_curve_fold1.png")

    # 3) Fold score chart
    _, macro_f1s, accs = summarize_folds(models_dir)
    if macro_f1s:
        plot_fold_scores(macro_f1s, accs, reports_dir / "cv_scores.png")

    print("Saved figures to:", reports_dir)

if __name__ == "__main__":
    main()
