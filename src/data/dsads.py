"""DSADS (UCI #256). 8 subjek, 25 Hz, 45 kanal (5 unit x acc/gyro/mag), 19 aktivitas.
Tiap file segmen = 5 detik = 125 baris -> 1 window 100 sampel per segmen (step 50 tidak muat 2x).
Fold: LOSO murni, 8 fold.
"""
from pathlib import Path

import numpy as np

from .base import Recording

NAME = "dsads"
FREQ = 25
WINDOW_SECONDS = 4
FOLDS = [[s] for s in range(1, 9)]
# Kode resmi: used_cols = 0..41, 42, 42, 44 -> kolom 42 DOBEL dan kolom 43 HILANG (bug).
# Default mengikuti resmi supaya angka sebanding; set official_cols=False untuk kolom benar 0..44.
OFFICIAL_COLS = list(range(42)) + [42, 42, 44]
LABELS = [f"a{i:02d}" for i in range(1, 20)]


def load(root, official_cols=True):
    cols = OFFICIAL_COLS if official_cols else list(range(45))
    xs, ys, subs, blocks = [], [], [], []
    block = 0
    for a in range(1, 20):
        for p in range(1, 9):
            for s in range(1, 61):
                f = next(Path(root).rglob(f"a{a:02d}/p{p}/s{s:02d}.txt"))
                d = np.loadtxt(f, delimiter=",", dtype=np.float32)[:, cols]
                xs.append(d)
                ys.append(np.full(len(d), a - 1))
                subs.append(np.full(len(d), p))
                blocks.append(np.full(len(d), block))
                block += 1
    return Recording(np.concatenate(xs), np.concatenate(ys), np.concatenate(subs), np.concatenate(blocks),
                     label_names=LABELS)
