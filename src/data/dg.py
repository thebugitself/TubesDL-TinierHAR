"""DG = Daphnet Freezing of Gait (UCI #245). 10 subjek, 17 rekaman, 64 Hz, 9 kanal (3 akselerometer:
pergelangan kaki, paha, badan), 2 kelas (No freeze / Freeze); label 0 ("Other") dibuang.

Mengikuti kode resmi: 1 rekaman (file SxxRyy.txt) = 1 blok, fold = leave-one-subject-out (10 fold).
"""
import re
from pathlib import Path

import numpy as np

from .base import Recording

NAME = "dg"
FREQ = 64
WINDOW_SECONDS = 4
FOLDS = [[s] for s in range(1, 11)]
LABELS = ["Other", "No freeze", "Freeze"]
CHANNELS = [f"acc_{a}_{p}" for p in ("ankle", "leg", "trunk") for a in "xyz"]


def load(root):
    files = sorted(Path(root).rglob("S[0-9][0-9]R[0-9][0-9].txt"))
    if len(files) != 17:  # sama dengan assert resmi: 17 rekaman
        raise FileNotFoundError(f"Butuh 17 file SxxRyy.txt di {root}, ditemukan {len(files)}")
    xs, ys, subs, blocks = [], [], [], []
    for b, f in enumerate(files):
        d = np.loadtxt(f)                       # kolom 0 = waktu (tidak dipakai), 1..9 sensor, 10 = label
        sub = int(re.match(r"S(\d+)R", f.name).group(1))
        xs.append(d[:, 1:10].astype(np.float32))
        ys.append(d[:, 10].astype(np.int64))
        subs.append(np.full(len(d), sub))
        blocks.append(np.full(len(d), b))
    return Recording(np.concatenate(xs), np.concatenate(ys), np.concatenate(subs), np.concatenate(blocks),
                     label_names=LABELS, null_labels=(0,), channel_names=CHANNELS)
