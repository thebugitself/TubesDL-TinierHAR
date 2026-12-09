"""PAMAP2 dataset parser, preprocessor, and LOSO fold builder for TinierHAR.

Specs from Bian et al. (ISWC '25), Table 1:
- Subjects: 9 (subject101 .. subject109) -> Leave-One-Subject-Out (9 folds)
- Classes: 12 ([1, 2, 3, 4, 5, 6, 7, 12, 13, 16, 17, 24])
- Channels: 18 (2x Acc/Gyro/Mag)
- Sampling rate: 100 Hz downsampled to 33 Hz (step=3)
- Sliding window: 4s (132 samples) with 2s overlap (step=66, 50% overlap)
- Output tensor shape per sample: (1, T, C) = (1, 132, 18)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

DEFAULT_ACTIVITY_IDS: List[int] = [1, 2, 3, 4, 5, 6, 7, 12, 13, 16, 17, 24]

# 18 channels: Hand IMU (Acc16g, Gyro, Mag) + Ankle IMU (Acc16g, Gyro, Mag)
DEFAULT_SENSOR_COLS: List[int] = [
    4, 5, 6, 10, 11, 12, 13, 14, 15,
    38, 39, 40, 44, 45, 46, 47, 48, 49,
]


class PAMAP2Dataset(Dataset):
    """PyTorch Dataset wrapping windowed PAMAP2 sensor arrays."""

    def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
        # x: (N, T, C) -> stored as (N, 1, T, C) for Conv2d backbone
        if x.ndim == 3:
            x = x[:, np.newaxis, :, :]
        self.x = torch.from_numpy(x.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.int64))

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]


def interpolate_nan(signals: np.ndarray) -> np.ndarray:
    """Linearly interpolate NaN values column-wise along the time axis."""
    df = pd.DataFrame(signals)
    df = df.interpolate(method="linear", axis=0, limit_direction="both")
    df = df.fillna(0.0)
    return df.to_numpy(dtype=np.float32)


def downsample_100_to_33(
    signals: np.ndarray, labels: np.ndarray, step: int = 3
) -> Tuple[np.ndarray, np.ndarray]:
    """Downsample 100 Hz PAMAP2 sequence to ~33 Hz by striding."""
    return signals[::step], labels[::step]


def _mode_label(window_labels: np.ndarray) -> int:
    """Return the most frequent integer label in a 1D window."""
    vals, counts = np.unique(window_labels, return_counts=True)
    return int(vals[np.argmax(counts)])


def create_sliding_windows(
    signals: np.ndarray,
    labels: np.ndarray,
    window_size: int = 132,
    step_size: int = 66,
    label_map: Optional[Dict[int, int]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Segment continuous (T_total, C) signals into (N, window_size, C) windows.

    Window label is the mode of sample labels inside the window. Windows whose
    mode is not in `label_map` (e.g. transient activity 0) are discarded.
    """
    if label_map is None:
        label_map = {aid: idx for idx, aid in enumerate(DEFAULT_ACTIVITY_IDS)}

    n_samples = signals.shape[0]
    n_channels = signals.shape[1]
    if n_samples < window_size:
        return (
            np.empty((0, window_size, n_channels), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )

    windows: List[np.ndarray] = []
    win_labels: List[int] = []

    for start in range(0, n_samples - window_size + 1, step_size):
        end = start + window_size
        mode = _mode_label(labels[start:end])
        if mode not in label_map:
            continue
        windows.append(signals[start:end])
        win_labels.append(label_map[mode])

    if not windows:
        return (
            np.empty((0, window_size, n_channels), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )

    return np.stack(windows, axis=0).astype(np.float32), np.array(
        win_labels, dtype=np.int64
    )


def load_pamap2_subject_file(
    file_path: str | Path,
    sensor_cols: Sequence[int] = DEFAULT_SENSOR_COLS,
    downsample_step: int = 3,
    window_size: int = 132,
    step_size: int = 66,
    activity_ids: Sequence[int] = DEFAULT_ACTIVITY_IDS,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load, interpolate, downsample, and window a single PAMAP2 .dat file."""
    raw = np.loadtxt(file_path, dtype=np.float32)
    labels = raw[:, 1].astype(np.int64)
    signals = raw[:, list(sensor_cols)]

    signals = interpolate_nan(signals)
    signals, labels = downsample_100_to_33(signals, labels, step=downsample_step)

    label_map = {int(aid): idx for idx, aid in enumerate(activity_ids)}
    return create_sliding_windows(
        signals=signals,
        labels=labels,
        window_size=window_size,
        step_size=step_size,
        label_map=label_map,
    )


def discover_pamap2_files(data_dir: str | Path) -> Dict[int, Path]:
    """Find subject101.dat .. subject109.dat under `data_dir`."""
    root = Path(data_dir)
    candidates = sorted(root.rglob("subject*.dat"))
    subject_files: Dict[int, Path] = {}
    for p in candidates:
        # Prefer Protocol/ files if both Protocol and Optional exist
        stem = p.stem.replace("subject", "")
        if not stem.isdigit():
            continue
        sid = int(stem)
        if sid not in subject_files or "protocol" in str(p).lower():
            subject_files[sid] = p
    if not subject_files:
        raise FileNotFoundError(
            f"No PAMAP2 subject*.dat files found under '{root}'. "
            "Download and extract the UCI PAMAP2 dataset first."
        )
    return dict(sorted(subject_files.items()))


def load_all_pamap2_subjects(
    cfg: Dict[str, Any],
) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """Load windowed (X, y) for every PAMAP2 subject."""
    ds_cfg = cfg.get("dataset", {})
    data_dir = ds_cfg.get("data_dir", "data/pamap2")
    sensor_cols = ds_cfg.get("sensor_cols", DEFAULT_SENSOR_COLS)
    downsample_step = int(ds_cfg.get("downsample_step", 3))
    window_size = int(ds_cfg.get("window_size", 132))
    step_size = int(ds_cfg.get("step_size", 66))
    activity_ids = ds_cfg.get("activity_ids", DEFAULT_ACTIVITY_IDS)

    subject_files = discover_pamap2_files(data_dir)
    subject_data: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for sid, fpath in subject_files.items():
        x, y = load_pamap2_subject_file(
            fpath,
            sensor_cols=sensor_cols,
            downsample_step=downsample_step,
            window_size=window_size,
            step_size=step_size,
            activity_ids=activity_ids,
        )
        if len(y) > 0:
            subject_data[sid] = (x, y)
    return subject_data


def normalize_splits(
    x_train: np.ndarray, x_val: np.ndarray, x_test: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Z-score normalize using mean and std fitted strictly on `x_train`."""
    mean = x_train.mean(axis=(0, 1), keepdims=True)
    std = x_train.std(axis=(0, 1), keepdims=True) + 1e-8
    return (
        (x_train - mean) / std,
        (x_val - mean) / std,
        (x_test - mean) / std,
    )


def build_loso_fold_loaders(
    subject_data: Dict[int, Tuple[np.ndarray, np.ndarray]],
    val_ratio: float = 0.1,
    batch_size: int = 64,
    num_workers: int = 2,
    normalize: bool = True,
    seed: int = 1,
) -> Iterator[Tuple[int, DataLoader, DataLoader, DataLoader, int, int]]:
    """Yield `(fold_id, train_loader, val_loader, test_loader, n_channels, n_classes)`."""
    subject_ids = sorted(subject_data.keys())
    all_labels = np.concatenate([y for _, y in subject_data.values()])
    n_classes = int(all_labels.max() + 1)
    n_channels = int(next(iter(subject_data.values()))[0].shape[2])

    for test_sid in subject_ids:
        x_test, y_test = subject_data[test_sid]
        train_x_list = [subject_data[s][0] for s in subject_ids if s != test_sid]
        train_y_list = [subject_data[s][1] for s in subject_ids if s != test_sid]
        x_pool = np.concatenate(train_x_list, axis=0)
        y_pool = np.concatenate(train_y_list, axis=0)

        stratify = y_pool if len(np.unique(y_pool)) > 1 else None
        try:
            x_train, x_val, y_train, y_val = train_test_split(
                x_pool,
                y_pool,
                test_size=val_ratio,
                random_state=seed,
                stratify=stratify,
            )
        except ValueError:
            x_train, x_val, y_train, y_val = train_test_split(
                x_pool, y_pool, test_size=val_ratio, random_state=seed
            )

        if normalize:
            x_train, x_val, x_test_norm = normalize_splits(x_train, x_val, x_test)
        else:
            x_test_norm = x_test

        train_loader = DataLoader(
            PAMAP2Dataset(x_train, y_train),
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        val_loader = DataLoader(
            PAMAP2Dataset(x_val, y_val),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        test_loader = DataLoader(
            PAMAP2Dataset(x_test_norm, y_test),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        yield test_sid, train_loader, val_loader, test_loader, n_channels, n_classes


def get_pamap2_folds(
    cfg: Dict[str, Any], seed: int = 1
) -> Iterator[Tuple[int, DataLoader, DataLoader, DataLoader, int, int]]:
    """High-level entry point called by `src/train.py` for PAMAP2 LOSO folds."""
    data_cfg = cfg.get("data", {})
    subject_data = load_all_pamap2_subjects(cfg)
    return build_loso_fold_loaders(
        subject_data=subject_data,
        val_ratio=float(data_cfg.get("val_ratio", 0.1)),
        batch_size=int(data_cfg.get("batch_size", 64)),
        num_workers=int(data_cfg.get("num_workers", 0)),
        normalize=bool(data_cfg.get("normalize", True)),
        seed=seed,
    )
