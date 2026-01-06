from __future__ import annotations

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from .preprocess import preprocess_and_window


class EMGWindowDataset(Dataset):
    """
    Dataset ở mức WINDOW (mỗi item = 1 window).
    Cache windows để không preprocess lặp lại mỗi epoch.
    """
    def __init__(self, df: pd.DataFrame, cfg):
        self.cfg = cfg
        self.X = []
        self.y = []
        self.pid = []  # NEW: patient_id cho từng window

        for _, row in df.iterrows():
            path = row["path"]
            label = int(row["label"])
            patient_id = str(row["patient_id"])  # NEW

            w = preprocess_and_window(
                path=path,
                fs_original=cfg.fs_original,
                fs_target=cfg.fs_target,
                notch_hz=cfg.notch_hz,
                notch_q=cfg.notch_q,
                bp_low_hz=cfg.bp_low_hz,
                bp_high_hz=cfg.bp_high_hz,
                window_sec=cfg.window_sec,
                overlap=cfg.overlap,
                min_rms=cfg.min_rms,
            )
            if w.shape[0] == 0:
                continue

            n = w.shape[0]
            self.X.append(w)  # (N, T)
            self.y.append(np.full((n,), label, dtype=np.int64))
            self.pid.append(np.full((n,), patient_id, dtype=object))  # NEW

        if not self.X:
            raise RuntimeError("No windows generated. Check preprocessing/min_rms/window settings.")

        self.X = np.concatenate(self.X, axis=0).astype(np.float32)  # (totalN, T)
        self.y = np.concatenate(self.y, axis=0).astype(np.int64)    # (totalN,)
        self.pid = np.concatenate(self.pid, axis=0).astype(str)     # (totalN,)  NEW

        # add channel dim for Conv1d: (N, 1, T)
        self.X = self.X[:, None, :]

    def __len__(self):
        return int(self.X.shape[0])

    def __getitem__(self, idx):
        # Return patient_id to support patient-level aggregation
        return self.X[idx], self.y[idx], self.pid[idx]

