"""MotionSense (A_DeviceMotion_data). 24 subjek, 50 Hz, 12 kanal (attitude roll/pitch/yaw, gravity xyz,
rotationRate xyz, userAcceleration xyz), 6 aktivitas.

Mengikuti kode resmi: tiap (subjek, aktivitas, trial) = 1 blok; fold = 6 fold x 4 subjek.
Struktur: <root>/A_DeviceMotion_data/<aktivitas>_<trial>/sub_<N>.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .base import Recording

NAME = "motionsense"
FREQ = 50
WINDOW_SECONDS = 4
FOLDS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20], [21, 22, 23, 24]]
LABELS = ["dws", "ups", "sit", "std", "wlk", "jog"]
TRIALS = {"dws": [1, 2, 11], "ups": [3, 4, 12], "wlk": [7, 8, 15], "jog": [9, 16], "sit": [5, 13], "std": [6, 14]}


def load(root):
    base = next(p for p in Path(root).rglob("A_DeviceMotion_data") if p.is_dir())
    xs, ys, subs, blocks = [], [], [], []
    b = 0
    for sub in range(1, 25):
        for act in ("dws", "ups", "wlk", "jog", "sit", "std"):
            for trial in TRIALS[act]:
                d = pd.read_csv(base / f"{act}_{trial}" / f"sub_{sub}.csv").drop(columns=["Unnamed: 0"])
                xs.append(d.to_numpy(np.float32))
                ys.append(np.full(len(d), LABELS.index(act), dtype=np.int64))
                subs.append(np.full(len(d), sub))
                blocks.append(np.full(len(d), b))
                b += 1
    channels = list(d.columns)
    return Recording(np.concatenate(xs), np.concatenate(ys), np.concatenate(subs), np.concatenate(blocks),
                     label_names=LABELS, channel_names=channels)
