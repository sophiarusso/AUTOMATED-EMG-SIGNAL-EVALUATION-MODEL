from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import GroupKFold
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

from .dataset import EMGWindowDataset
from .model import EMG1DCNN

def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def ensure_dirs(*paths: Path):
    for p in paths:
        p.mkdir(parents=True, exist_ok=True)

@torch.no_grad()
def eval_loader(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    probs_all, pids_all = [], []

    for xb, yb, pid in loader:
        xb = xb.to(device)
        logits = model(xb)

        prob = torch.softmax(logits, dim=1).cpu().numpy()   # (B, 3)
        pred = np.argmax(prob, axis=1)                      # (B,)

        y_true.append(yb.numpy())
        y_pred.append(pred)
        probs_all.append(prob)

        # pid trong dataset là string -> collate default thành list[str]
        pids_all.append(np.asarray(pid).astype(str))

    y_true = np.concatenate(y_true).astype(int)
    y_pred = np.concatenate(y_pred).astype(int)
    probs_all = np.concatenate(probs_all).astype(float)
    pids_all = np.concatenate(pids_all).astype(str)

    return y_true, y_pred, probs_all, pids_all

def aggregate_patient_meanprob(y_true, probs, pids, n_classes=3):
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs).astype(float)
    pids = np.asarray(pids).astype(str)

    uniq = np.unique(pids)
    y_true_pat = []
    y_pred_pat = []
    mean_prob_by_patient = {}

    for pid in uniq:
        idx = (pids == pid)

        # true label per patient: majority (safe)
        tl = y_true[idx]
        true_label = int(np.bincount(tl, minlength=n_classes).argmax())
        y_true_pat.append(true_label)

        mean_prob = probs[idx].mean(axis=0)
        mean_prob_by_patient[pid] = mean_prob.tolist()

        pred_label = int(np.argmax(mean_prob))
        y_pred_pat.append(pred_label)

    return np.array(y_true_pat, dtype=int), np.array(y_pred_pat, dtype=int), mean_prob_by_patient

def make_patient_report(y_true_pat, y_pred_pat):
    rep = classification_report(
        y_true_pat, y_pred_pat,
        labels=[0,1,2],
        target_names=["healthy","myopathy","neuropathy"],
        output_dict=True,
        zero_division=0
    )
    cm = confusion_matrix(y_true_pat, y_pred_pat, labels=[0,1,2])
    return rep, cm

def train_groupkfold(df: pd.DataFrame, cfg):
    
    ensure_dirs(cfg.models_dir, cfg.reports_dir)
    set_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    X = df["path"].values
    y = df["label"].values.astype(int)
    groups = df["patient_id"].values.astype(str)

    gkf = GroupKFold(n_splits=cfg.n_folds)

    fold_reports = []
    fold_cms = []
    fold_reports_patient = []
    fold_cms_patient = []

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y, groups), start=1):
        print(f"\n===== FOLD {fold}/{cfg.n_folds} =====")

        df_train = df.iloc[tr_idx].reset_index(drop=True)
        df_val = df.iloc[va_idx].reset_index(drop=True)

        # class weights tính theo file-level label
        classes = np.unique(df_train["label"].values.astype(int))
        cw = compute_class_weight("balanced", classes=classes, y=df_train["label"].values.astype(int))
        class_weight = np.ones(3, dtype=np.float32)
        for c, w in zip(classes, cw):
            class_weight[int(c)] = float(w)

        class_weight_t = torch.tensor(class_weight, dtype=torch.float32, device=device)
        print("Class weights:", class_weight.tolist())

        # Build datasets (cache windows)
        train_ds = EMGWindowDataset(df_train, cfg)
        val_ds = EMGWindowDataset(df_val, cfg)

        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=torch.cuda.is_available(),
        )

        model = EMG1DCNN(n_classes=3).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        criterion = torch.nn.CrossEntropyLoss(weight=class_weight_t)

        best_macro_f1 = -1.0
        bad_epochs = 0

        fold_dir = cfg.models_dir / f"fold_{fold}"
        ensure_dirs(fold_dir)

        history = {"train_loss": [], "val_macro_f1": []}

        for epoch in range(1, cfg.epochs + 1):
            model.train()
            running = 0.0

            for xb, yb, pid in tqdm(train_loader, desc=f"Epoch {epoch}/{cfg.epochs}", leave=False):
                xb = xb.to(device)
                yb = yb.to(device)

                optimizer.zero_grad(set_to_none=True)
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()

                running += float(loss.item()) * xb.size(0)

            train_loss = running / len(train_ds)

            # validation
            y_true, y_pred, _, _ = eval_loader(model, val_loader, device)
            report = classification_report(
                y_true, y_pred,
                labels=[0,1,2],
                target_names=["healthy","myopathy","neuropathy"],
                output_dict=True,
                zero_division=0
            )
            macro_f1 = float(report["macro avg"]["f1-score"])

            history["train_loss"].append(train_loss)
            history["val_macro_f1"].append(macro_f1)

            print(f"Epoch {epoch}: train_loss={train_loss:.4f}  val_macro_f1={macro_f1:.4f}")

            # early stopping by macro-F1
            if macro_f1 > best_macro_f1 + 1e-4:
                best_macro_f1 = macro_f1
                bad_epochs = 0
                torch.save(model.state_dict(), fold_dir / "best.pt")
            else:
                bad_epochs += 1
                if bad_epochs >= cfg.patience:
                    print("Early stopping.")
                    break

        # Load best and final eval
        model.load_state_dict(torch.load(fold_dir / "best.pt", map_location=device))
        y_true, y_pred, val_probs, val_pids = eval_loader(model, val_loader, device)

        report = classification_report(
            y_true, y_pred,
            labels=[0,1,2],
            target_names=["healthy","myopathy","neuropathy"],
            output_dict=True,
            zero_division=0
        )
        cm = confusion_matrix(y_true, y_pred, labels=[0,1,2])
        # --- Patient-level aggregation (NEW) ---
        y_true_pat, y_pred_pat, mean_prob_by_patient = aggregate_patient_meanprob(
            y_true=y_true,
            probs=val_probs,
            pids=val_pids,
            n_classes=3
        )
        pat_report, pat_cm = make_patient_report(y_true_pat, y_pred_pat)
        fold_reports_patient.append(pat_report)
        fold_cms_patient.append(pat_cm)


        with open(fold_dir / "report_patient.json", "w", encoding="utf-8") as f:
            json.dump(pat_report, f, ensure_ascii=False, indent=2)
        np.save(fold_dir / "confusion_matrix_patient.npy", pat_cm)

        with open(fold_dir / "patient_mean_prob.json", "w", encoding="utf-8") as f:
            json.dump(mean_prob_by_patient, f, ensure_ascii=False, indent=2)

        print("Fold PATIENT macro-F1:", pat_report["macro avg"]["f1-score"])
        # --- End Patient-level aggregation ---

        fold_reports.append(report)
        fold_cms.append(cm)

        with open(fold_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
        with open(fold_dir / "report.json", "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        np.save(fold_dir / "confusion_matrix.npy", cm)

        print("Fold macro-F1:", report["macro avg"]["f1-score"])

    # Summary
    macro_f1s = [r["macro avg"]["f1-score"] for r in fold_reports]
    accs = [r["accuracy"] for r in fold_reports]

    summary = {
        "folds": cfg.n_folds,
        "macro_f1_mean": float(np.mean(macro_f1s)),
        "macro_f1_std": float(np.std(macro_f1s)),
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs)),
    }

    with open(cfg.reports_dir / "cv_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    mean_cm = np.mean(np.stack(fold_cms, axis=0), axis=0)
    np.save(cfg.reports_dir / "mean_confusion_matrix.npy", mean_cm)

    print("\n===== CV SUMMARY =====")
    print(summary)
    # ===== PATIENT-LEVEL SUMMARY (NEW) =====
    pat_macro_f1s = [r["macro avg"]["f1-score"] for r in fold_reports_patient]
    pat_accs = [r["accuracy"] for r in fold_reports_patient]

    patient_summary = {
        "folds": cfg.n_folds,
        "macro_f1_patient_mean": float(np.mean(pat_macro_f1s)),
        "macro_f1_patient_std": float(np.std(pat_macro_f1s)),
        "accuracy_patient_mean": float(np.mean(pat_accs)),
        "accuracy_patient_std": float(np.std(pat_accs)),
    }

    with open(cfg.reports_dir / "cv_summary_patient.json", "w", encoding="utf-8") as f:
        json.dump(patient_summary, f, ensure_ascii=False, indent=2)

    mean_pat_cm = np.mean(np.stack(fold_cms_patient, axis=0), axis=0)
    np.save(cfg.reports_dir / "mean_confusion_matrix_patient.npy", mean_pat_cm)

    print("\n===== PATIENT-LEVEL CV SUMMARY =====")
    print(patient_summary)

