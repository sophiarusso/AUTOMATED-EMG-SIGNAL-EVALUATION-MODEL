import numpy as np
from src.config import Config
from src.dataset_index import build_index
from src.train import train_groupkfold
from src.evaluate import plot_confusion_matrix

def main():
    cfg = Config()

    df = build_index(cfg.data_raw)
    print(df.head())
    print("Total files:", len(df))
    print("Label counts:\n", df["label"].value_counts())

    train_groupkfold(df, cfg)

    mean_cm_path = cfg.reports_dir / "mean_confusion_matrix.npy"
    if mean_cm_path.exists():
        cm = np.load(mean_cm_path)
        plot_confusion_matrix(cm, cfg.reports_dir / "mean_confusion_matrix.png")
        print("Saved:", cfg.reports_dir / "mean_confusion_matrix.png")

if __name__ == "__main__":
    main()

