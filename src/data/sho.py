"""SHO = Shoaib dkk. (Sensors Fusion). 10 partisipan, 50 Hz, 5 posisi tubuh (saku kiri/kanan, pergelangan,
lengan atas, ikat pinggang) x 12 kanal (acc, lacc, gyro, mag xyz) = 60 kanal, 7 aktivitas.

Mengikuti kode resmi: 1 file Participant_<N>.csv = 1 blok (2 baris header dilewati); NaN diinterpolasi
linear; typo label "upsatirs" diperbaiki jadi "upstairs"; fold = 5 fold x 2 subjek.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .base import Recording

NAME = "sho"
FREQ = 50
WINDOW_SECONDS = 4
FOLDS = [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]]
LABELS = ["walking", "standing", "jogging", "sitting", "biking", "upstairs", "downstairs"]
POSITIONS = ["Left_pocket", "Right_pocket", "Wrist", "Upper_arm", "Belt"]
SENSORS = ["acc_x", "acc_y", "acc_z", "lacc_x", "lacc_y", "lacc_z", "Gyro_x", "Gyro_y", "Gyro_z",
           "mag_x", "mag_y", "mag_z"]
CHANNELS = [f"{s}_{p}" for p in POSITIONS for s in SENSORS]
# kolom pada file: tiap posisi mulai di 1, 15, 29, 43, 57 (12 kolom), label di kolom 69
USED_COLS = [c for start in (1, 15, 29, 43, 57) for c in range(start, start + 12)]
LABEL_COL = 69


def load(root):
    files = [f for f in Path(root).rglob("Participant_*.csv")]
    if len(files) != 10:  # sama dengan assert resmi
        raise FileNotFoundError(f"Butuh 10 file Participant_<N>.csv di {root}, ditemukan {len(files)}")
    xs, ys, subs, blocks = [], [], [], []
    for f in sorted(files, key=lambda p: int(p.stem.split("_")[1])):
        sub = int(f.stem.split("_")[1])
        d = pd.read_csv(f, skiprows=[0, 1], header=None)
        lab = d.iloc[:, LABEL_COL].replace({"upsatirs": "upstairs"}).map({n: i for i, n in enumerate(LABELS)})
        x = d.iloc[:, USED_COLS].interpolate(method="linear", limit_direction="both")
        xs.append(x.to_numpy(np.float32))
        ys.append(lab.to_numpy(np.int64))
        subs.append(np.full(len(d), sub))
        blocks.append(np.full(len(d), sub))
    return Recording(np.concatenate(xs), np.concatenate(ys), np.concatenate(subs), np.concatenate(blocks),
                     label_names=LABELS, channel_names=CHANNELS)
