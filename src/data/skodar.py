"""SKODAR = Skoda Mini Checkpoint (sensor di lengan kanan). 1 subjek, 10 sensor akselerometer = 30 kanal,
~98 Hz di-downsample 3x (ambil tiap sampel ke-3) jadi ~33 Hz, 10 kelas (+ "null class" 32 dibuang).

Karena hanya 1 subjek, kode resmi memakai mode SOCV, BUKAN split per subjek: semua window diacak lalu
dibagi 5 bagian sama besar, tiap bagian bergantian jadi test (5 fold); standardisasi memakai SEMUA data.
Itu ditangani oleh `RandomWindowCV` di base.py (CV_MODE = "random_windows").
(Paper menyebut leave-one-session-out; lihat docs/DISCREPANCIES.md.)
"""
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from .base import Recording

NAME = "skodar"
FREQ = 33
WINDOW_SECONDS = 4
CV_MODE = "random_windows"
FOLDS = [0, 1, 2, 3, 4]            # 5 bagian acak
LABEL_IDS = [32, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57]   # 32 = null class
LABELS = ["null class", "write on notepad", "open hood", "close hood", "check gaps on the front door",
          "open left front door", "close left front door", "close both left door", "check trunk gaps",
          "open and close trunk", "check steering wheel"]
# kolom pada matriks: 0 = label; sensor s memakai kolom 2+7s, 3+7s, 4+7s (x, y, z)
USED_COLS = sorted([0] + [2 + 7 * s for s in range(10)] + [3 + 7 * s for s in range(10)] + [4 + 7 * s for s in range(10)])
CHANNELS = [f"acc_{a}_{i}" for i in range(1, 11) for a in "xyz"]


def load(root):
    f = next(Path(root).rglob("right_classall_clean.mat"))
    m = loadmat(f, squeeze_me=True)
    mat = m[next(k for k in m if not k.startswith("__"))]
    mat = mat[:, USED_COLS][::3]                       # tiap sampel ke-3 (resmi)
    to_index = {v: i for i, v in enumerate(LABEL_IDS)}
    y = np.array([to_index[int(v)] for v in mat[:, 0]], dtype=np.int64)
    n = len(y)
    return Recording(mat[:, 1:].astype(np.float32), y, np.ones(n, dtype=np.int64), np.zeros(n, dtype=np.int64),
                     label_names=LABELS, null_labels=(0,), channel_names=CHANNELS)
