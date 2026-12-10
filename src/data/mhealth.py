"""MHEALTH (UCI #319). 10 subjek, 50 Hz, 23 kanal sensor, 12 aktivitas (+ kelas 0 'null' dibuang).

Fold: mengikuti kode resmi -> 5 fold berisi 2 subjek ([1,2],[3,4],...), BUKAN LOSO murni
(paper bilang leave-one-subject-out). Lihat docs/DISCREPANCIES.md.
"""
from pathlib import Path

import numpy as np

try:
    import pandas as pd
except ImportError:  # fallback ringan jika pandas belum terpasang
    pd = None

from .base import Recording

NAME = "mhealth"
FREQ = 50
WINDOW_SECONDS = 4
FOLDS = [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]]
LABELS = [
    "null",
    "Standing still",
    "Sitting and relaxing",
    "Lying down",
    "Walking",
    "Climbing stairs",
    "Waist bends forward",
    "Frontal elevation of arms",
    "Knees bending",
    "Cycling",
    "Jogging",
    "Running",
    "Jump front & back",
]


def _interpolate_linear_both(arr):
    """Interpolasi linear per kolom dengan ekstrapolasi ujung (setara pandas limit_direction='both')."""
    if not np.isnan(arr).any():
        return arr
    out = arr.copy()
    idx = np.arange(out.shape[0])
    for col in range(out.shape[1]):
        valid = ~np.isnan(out[:, col])
        if valid.any() and not valid.all():
            out[~valid, col] = np.interp(idx[~valid], idx[valid], out[valid, col])
    return out


def _read_subject_log(path):
    if pd is not None:
        d = pd.read_csv(path, sep=r"\s+", header=None)
        d = d.interpolate(method="linear", limit_direction="both")
        return d.iloc[:, :23].to_numpy(np.float32), d.iloc[:, 23].to_numpy(np.int64)

    raw = np.loadtxt(path, dtype=np.float64)
    if raw.ndim == 1:
        raw = raw[None, :]
    raw = _interpolate_linear_both(raw)
    return raw[:, :23].astype(np.float32), raw[:, 23].astype(np.int64)


def load(root):
    """Muat 10 subjek MHEALTH menjadi satu Recording kontinu per subjek."""
    root_path = Path(root)
    xs, ys, subs = [], [], []
    for s in range(1, 11):
        f = next(root_path.rglob(f"mHealth_subject{s}.log"), None)
        if f is None:
            raise FileNotFoundError(f"Berkas mHealth_subject{s}.log tidak ditemukan di {root_path}")
        x_s, y_s = _read_subject_log(f)
        xs.append(x_s)
        ys.append(y_s)
        subs.append(np.full(len(y_s), s, dtype=np.int64))
    subject = np.concatenate(subs)
    # 1 blok per subjek: window kontinu, bisa melintasi pergantian aktivitas (drop_transition=False di resmi)
    return Recording(
        np.concatenate(xs),
        np.concatenate(ys),
        subject,
        block=subject.copy(),
        label_names=LABELS,
        null_labels=(0,),
    )
