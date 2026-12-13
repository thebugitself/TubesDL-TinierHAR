"""USC-HAD. Kode resmi memakai 14 subjek, 12 aktivitas, 5 trial per aktivitas, 100 Hz, 6 kanal
(acc xyz + gyro xyz). Tidak ada kelas null.

Mengikuti kode resmi: 1 trial (Subject<s>/a<act>t<trial>.mat) = 1 blok; fold = 7 fold x 2 subjek.
(Table 1 paper menulis 7 subjek, kode resmi memakai 14: lihat docs/DISCREPANCIES.md.)
"""
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from .base import Recording

NAME = "uschad"
FREQ = 100
WINDOW_SECONDS = 4
FOLDS = [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10], [11, 12], [13, 14]]
LABELS = ["Walking Forward", "Walking Left", "Walking Right", "Walking Upstairs", "Walking Downstairs",
          "Running Forward", "Jumping Up", "Sitting", "Standing", "Sleeping", "Elevator Up", "Elevator Down"]
CHANNELS = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]


def load(root):
    base = next(p.parent for p in Path(root).rglob("Subject1") if p.is_dir())
    xs, ys, subs, blocks = [], [], [], []
    b = 0
    for sub in range(1, 15):
        for act in range(1, 13):
            for trial in range(1, 6):
                m = loadmat(base / f"Subject{sub}" / f"a{act}t{trial}.mat")
                x = np.asarray(m["sensor_readings"], dtype=np.float32)[:, :6]
                xs.append(x)
                ys.append(np.full(len(x), act - 1, dtype=np.int64))
                subs.append(np.full(len(x), sub))
                blocks.append(np.full(len(x), b))
                b += 1
    return Recording(np.concatenate(xs), np.concatenate(ys), np.concatenate(subs), np.concatenate(blocks),
                     label_names=LABELS, channel_names=CHANNELS)
