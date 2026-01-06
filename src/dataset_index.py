import re
from pathlib import Path
import pandas as pd

LABEL_MAP = {"Hea": 0, "Myo": 1, "Neu": 2}
LABEL_NAMES = ["healthy", "myopathy", "neuropathy"]

def _infer_label_from_name(stem: str) -> str:
    m = re.search(r"_(Hea|Myo|Neu)\b", stem)
    if not m:
        raise ValueError(f"Cannot infer label from filename: {stem}")
    return m.group(1)

def _infer_patient_id_from_name(stem: str) -> str:
    # EMG004_02_LD_Hea -> patient 02
    parts = stem.split("_")
    if len(parts) < 4:
        raise ValueError(f"Unexpected filename format: {stem}")
    return str(parts[1])

def build_index(data_raw: Path) -> pd.DataFrame:
    if not data_raw.exists():
        raise FileNotFoundError(f"Raw data folder not found: {data_raw}")

    files = list(data_raw.rglob("*.asc"))
    if not files:
        raise FileNotFoundError(f"No .asc found under {data_raw}")

    rows = []
    for p in files:
        stem = p.stem
        label_code = _infer_label_from_name(stem)
        patient_id = _infer_patient_id_from_name(stem)

        lower_parts = [x.lower() for x in p.parts]
        if "deltoid" in lower_parts:
            muscle = "deltoid"
        elif "biceps" in lower_parts:
            muscle = "biceps"
        else:
            muscle = "unknown"

        rows.append({
            "path": str(p),
            "label": LABEL_MAP[label_code],
            "label_str": label_code,
            "patient_id": patient_id,
            "muscle": muscle,
        })

    df = pd.DataFrame(rows).sort_values(["patient_id", "muscle", "label"]).reset_index(drop=True)
    return df

