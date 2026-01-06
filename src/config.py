from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class Config:
    # Paths
    project_root: Path = Path(__file__).resolve().parents[1]
    data_raw: Path = project_root / "data" / "raw"
    outputs: Path = project_root / "outputs"
    models_dir: Path = outputs / "models"
    reports_dir: Path = outputs / "reports"

    # Signal
    fs_original: int = 32768
    fs_target: int = 2048

    notch_hz: float = 50.0
    notch_q: float = 30.0

    bp_low_hz: float = 20.0
    bp_high_hz: float = 900.0  # <= fs_target/2 (Nyquist 1024)

    # Windowing
    window_sec: float = 1.0
    overlap: float = 0.5
    min_rms: float = 1e-4

    # Training
    seed: int = 42
    batch_size: int = 128
    epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 6
    num_workers: int = 0  # Windows: 0 cho ổn định

    # CV
    n_folds: int = 5

