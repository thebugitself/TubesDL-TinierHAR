"""UCI-HAR (UCI #240), raw 'Inertial Signals'. 30 subjek, 50 Hz, 9 kanal, 6 aktivitas.

Kode resmi: window = segmen 128 sampel (2.56 s) bawaan dataset, tidak di-slide ulang
(paper bilang 4 s; MACs 637.4K di Fig. 2 hanya cocok dengan T=128). Fold: 10 fold x 3 subjek.
"""
from pathlib import Path

import numpy as np

from .base import Recording

NAME = "uci"
FREQ = 50
WINDOW_SECONDS = 2.56
FOLDS = [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12], [13, 14, 15],
         [16, 17, 18], [19, 20, 21], [22, 23, 24], [25, 26, 27], [28, 29, 30]]
CHANNELS = ["body_acc_x", "body_acc_y", "body_acc_z", "body_gyro_x", "body_gyro_y", "body_gyro_z",
            "total_acc_x", "total_acc_y", "total_acc_z"]
LABELS = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]


def load(root):
    # folder yang berisi train/Inertial Signals (abaikan __MACOSX dsb.)
    base = next(p.parent.parent for p in Path(root).rglob("Inertial Signals") if p.parent.name == "train")
    xs, ys, subs, blocks = [], [], [], []
    seg = 0
    for split in ["train", "test"]:
        sig = np.stack([np.loadtxt(base / split / "Inertial Signals" / f"{c}_{split}.txt")
                        for c in CHANNELS], axis=-1)                       # (n_seg, 128, 9)
        y = np.loadtxt(base / split / f"y_{split}.txt", dtype=int) - 1     # 1..6 -> 0..5
        s = np.loadtxt(base / split / f"subject_{split}.txt", dtype=int)
        n, T, _ = sig.shape
        xs.append(sig.reshape(n * T, -1).astype(np.float32))
        ys.append(np.repeat(y, T))
        subs.append(np.repeat(s, T))
        blocks.append(np.repeat(np.arange(seg, seg + n), T))  # tiap segmen = 1 blok = tepat 1 window
        seg += n
    return Recording(np.concatenate(xs), np.concatenate(ys), np.concatenate(subs), np.concatenate(blocks),
                     label_names=LABELS, channel_names=CHANNELS)
