"""WISDM v1.1 (aktivitas dari akselerometer smartphone). 36 subjek, 20 Hz, 3 kanal (acc xyz), 6 kelas.

Kode resmi membaca `WISDM_ar_v1.1_raw_repaired.txt` (versi raw yang sudah dibersihkan). Di sini file raw
dibaca langsung dengan membuang baris rusak dan nilai kosong (setara dropna di kode resmi).
Mengikuti kode resmi: 1 blok = deretan baris berurutan dari subjek yang sama; fold = 10 fold x 3-4 subjek.
"""
from pathlib import Path

import numpy as np

from .base import Recording

NAME = "wisdm"
FREQ = 20
WINDOW_SECONDS = 4
FOLDS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20],
         [21, 22, 23, 24], [25, 26, 27], [28, 29, 30], [31, 32, 33], [34, 35, 36]]
LABELS = ["Walking", "Jogging", "Sitting", "Standing", "Upstairs", "Downstairs"]
CHANNELS = ["acc_x", "acc_y", "acc_z"]


def _records(path):
    """Baris 'user,aktivitas,timestamp,x,y,z;' (satu baris bisa berisi beberapa record dipisah ';')."""
    to_index = {n: i for i, n in enumerate(LABELS)}
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            for rec in line.strip().split(";"):
                parts = rec.strip().split(",")
                if len(parts) != 6 or parts[1] not in to_index:
                    continue
                try:
                    yield int(parts[0]), to_index[parts[1]], float(parts[3]), float(parts[4]), float(parts[5])
                except ValueError:
                    continue  # nilai kosong / rusak -> dibuang


def load(root):
    cands = sorted(Path(root).rglob("WISDM_ar_v1.1_raw*.txt"), key=lambda p: "repaired" not in p.name)
    if not cands:
        raise FileNotFoundError(f"WISDM_ar_v1.1_raw*.txt tidak ditemukan di {root}")
    rows = np.array(list(_records(cands[0])), dtype=np.float64)   # (N, 5): sub, label, x, y, z
    sub = rows[:, 0].astype(np.int64)
    block = np.cumsum(np.concatenate([[1], sub[1:] != sub[:-1]]))  # blok baru tiap pergantian subjek
    return Recording(rows[:, 2:5].astype(np.float32), rows[:, 1].astype(np.int64), sub, block,
                     label_names=LABELS, channel_names=CHANNELS)
