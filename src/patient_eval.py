# src/patient_eval.py
from __future__ import annotations

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score


def aggregate_patient_predictions(
    y_true_window: np.ndarray,
    prob_window: np.ndarray,
    patient_ids: np.ndarray,
    method: str = "mean_prob",
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Aggregate window-level predictions into patient-level predictions.

    Inputs:
      - y_true_window: shape [N_windows], int labels (0/1/2)
      - prob_window:   shape [N_windows, n_classes], softmax probabilities
      - patient_ids:   shape [N_windows], patient id (string/int)
      - method:
          * "mean_prob": patient prob = mean(prob_window) over windows, pred = argmax(prob)
          * "majority":  patient pred = majority vote of argmax(prob_window)

    Returns:
      - y_true_patient: shape [N_patients]
      - y_pred_patient: shape [N_patients]
      - patient_prob:   dict patient_id -> mean prob vector (always computed)
    """
    y_true_window = np.asarray(y_true_window)
    prob_window = np.asarray(prob_window)
    patient_ids = np.asarray(patient_ids)

    assert y_true_window.ndim == 1, "y_true_window must be 1D"
    assert prob_window.ndim == 2, "prob_window must be 2D"
    assert len(y_true_window) == len(prob_window) == len(patient_ids), "length mismatch"

    uniq_patients = np.unique(patient_ids)

    y_true_pat = []
    y_pred_pat = []
    patient_prob = {}

    # window predicted label
    y_pred_window = prob_window.argmax(axis=1)

    for pid in uniq_patients:
        idx = (patient_ids == pid)

        # True label for a patient: should be consistent, but safe fallback to majority
        true_labels = y_true_window[idx]
        true_label = int(np.bincount(true_labels).argmax())
        y_true_pat.append(true_label)

        # Mean prob for patient (robust & recommended)
        mean_prob = prob_window[idx].mean(axis=0)
        patient_prob[str(pid)] = mean_prob.tolist()

        if method == "mean_prob":
            pred_label = int(np.argmax(mean_prob))
        elif method == "majority":
            pred_label = int(np.bincount(y_pred_window[idx]).argmax())
        else:
            raise ValueError(f"Unknown method: {method}")

        y_pred_pat.append(pred_label)

    return np.array(y_true_pat, dtype=int), np.array(y_pred_pat, dtype=int), patient_prob


def patient_level_metrics(
    y_true_patient: np.ndarray,
    y_pred_patient: np.ndarray,
    class_names: list[str] | None = None
) -> dict:
    """
    Returns a dict compatible with your existing report.json style:
      - accuracy
      - macro_f1
      - classification_report (per class + macro avg)
      - confusion_matrix (as nested list)
    """
    y_true_patient = np.asarray(y_true_patient)
    y_pred_patient = np.asarray(y_pred_patient)

    acc = float(accuracy_score(y_true_patient, y_pred_patient))
    macro_f1 = float(f1_score(y_true_patient, y_pred_patient, average="macro"))

    # sklearn report is nice for detailed metrics
    labels = np.unique(np.concatenate([y_true_patient, y_pred_patient]))
    target_names = class_names if class_names is not None else None

    rep = classification_report(
        y_true_patient, y_pred_patient,
        labels=labels,
        target_names=[target_names[i] for i in labels] if target_names else None,
        output_dict=True,
        zero_division=0
    )

    cm = confusion_matrix(y_true_patient, y_pred_patient, labels=labels)

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "labels_in_report": labels.tolist(),
        "classification_report": rep,
        "confusion_matrix": cm.tolist()
    }

