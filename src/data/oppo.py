"""OPPO = Opportunity (UCI #226). 4 subjek, 24 rekaman (ADL1-5 + Drill per subjek), 30 Hz.
77 kanal (IMU BACK/RUA/RLA/LUA/LLA = 45, sepatu kiri + kanan = 32), 18 kelas (label "ML_Both_Arms").

Mengikuti kode resmi: kolom dipilih persis seperti daftar `USED_COLS`; NaN diinterpolasi linear per
rekaman; kelas 0 ("Other") TIDAK dibuang (ikut sebagai 1 dari 18 kelas); 1 rekaman = 1 blok;
fold = leave-one-subject-out (4 fold).
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .base import Recording

NAME = "oppo"
FREQ = 30
WINDOW_SECONDS = 4
FOLDS = [[1], [2], [3], [4]]
# indeks kolom (0-based) pada file .dat: 5 IMU badan (9 kanal), lalu sepatu kiri dan kanan (16 kanal)
USED_COLS = (list(range(37, 46)) + list(range(50, 59)) + list(range(63, 72)) + list(range(76, 85))
             + list(range(89, 98)) + list(range(102, 118)) + list(range(118, 134)))
LABEL_COL = 249
LABEL_IDS = [0, 406516, 406517, 404516, 404517, 406520, 404520, 406505, 404505, 406519, 404519,
             406511, 404511, 406508, 404508, 408512, 407521, 405506]
LABELS = ["Other", "Open Door 1", "Open Door 2", "Close Door 1", "Close Door 2", "Open Fridge",
          "Close Fridge", "Open Dishwasher", "Close Dishwasher", "Open Drawer 1", "Close Drawer 1",
          "Open Drawer 2", "Close Drawer 2", "Open Drawer 3", "Close Drawer 3", "Clean Table",
          "Drink from Cup", "Toggle Switch"]


def load(root):
    files = sorted(Path(root).rglob("S[1-4]-*.dat"))
    if len(files) != 24:  # sama dengan assert resmi
        raise FileNotFoundError(f"Butuh 24 file S<n>-ADL/Drill.dat di {root}, ditemukan {len(files)}")
    to_index = {v: i for i, v in enumerate(LABEL_IDS)}
    xs, ys, subs, blocks = [], [], [], []
    for b, f in enumerate(files):
        d = pd.read_csv(f, sep=r"\s+", header=None, usecols=USED_COLS + [LABEL_COL])
        d = d.interpolate(method="linear", limit_direction="both")
        y = d[LABEL_COL].astype(np.int64).map(to_index)
        if y.isna().any():
            raise ValueError(f"Label tidak dikenal di {f.name}")
        xs.append(d[USED_COLS].to_numpy(np.float32))
        ys.append(y.to_numpy(np.int64))
        subs.append(np.full(len(d), int(re.match(r"S(\d)", f.name).group(1))))
        blocks.append(np.full(len(d), b))
    return Recording(np.concatenate(xs), np.concatenate(ys), np.concatenate(subs), np.concatenate(blocks),
                     label_names=LABELS)
