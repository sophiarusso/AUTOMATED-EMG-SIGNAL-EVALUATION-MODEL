from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def plot_confusion_matrix(cm: np.ndarray, out_path: Path, class_names=None):
    if class_names is None:
        class_names = ["healthy", "myopathy", "neuropathy"]

    fig = plt.figure()
    ax = plt.gca()
    im = ax.imshow(cm, interpolation="nearest")
    plt.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True label",
        xlabel="Predicted label",
        title="Mean Confusion Matrix"
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]:.1f}", ha="center", va="center")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
