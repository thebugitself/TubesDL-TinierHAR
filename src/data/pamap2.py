"""PAMAP2 (UCI #231), folder Protocol. 9 subjek, 100 Hz -> di-downsample 3x jadi 33 Hz,
18 kanal (acc 16g + gyro dari 3 IMU: hand, chest, ankle), 12 aktivitas (+ 'other' dibuang).
Fold: LOSO murni, 9 fold.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .base import Recording

NAME = "pamap2"
FREQ = 33
WINDOW_SECONDS = 4
FOLDS = [[s] for s in range(1, 10)]
# kolom .dat: 1=label; hand acc16g 4-6, gyro 10-12; chest 21-23, 27-29; ankle 38-40, 44-46 (resmi)
USED_COLS = [4, 5, 6, 10, 11, 12, 21, 22, 23, 27, 28, 29, 38, 39, 40, 44, 45, 46]
ACTIVITY_IDS = [0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 16, 17, 24]
LABELS = ["other", "lying", "sitting", "standing", "walking", "running", "cycling", "nordic walking",
          "ascending stairs", "descending stairs", "vacuum cleaning", "ironing", "rope jumping"]


def load(root):
    to_index = {a: i for i, a in enumerate(ACTIVITY_IDS)}
    xs, ys, subs = [], [], []
    for s in range(1, 10):
        f = next(Path(root).rglob(f"Protocol/subject10{s}.dat"))
        d = pd.read_csv(f, sep=r"\s+", header=None)
        d = d[[1] + USED_COLS].interpolate(method="linear", limit_direction="both")  # NaN -> interpolasi (resmi)
        d = d.iloc[::3]  # 100 Hz -> 33 Hz (resmi: ambil tiap sampel ke-3)
        xs.append(d.iloc[:, 1:].to_numpy(np.float32))
        ys.append(d.iloc[:, 0].astype(int).map(to_index).to_numpy())
        subs.append(np.full(len(d), s))
    subject = np.concatenate(subs)
    return Recording(np.concatenate(xs), np.concatenate(ys), subject, block=subject.copy(),
                     label_names=LABELS, null_labels=(0,))
