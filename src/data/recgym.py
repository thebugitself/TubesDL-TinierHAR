"""RecGym (UCI #1128). 10 subjek, 20 Hz, sensor di pergelangan tangan: acc(3) + gyro(3) + kapasitif(1) = 7 kanal,
12 kelas termasuk 'Null' (Table 1 paper menulis 7 kelas/12 kanal; kode resmi & Fig. 2 -> 12 kelas/7 kanal).

Fold resmi: LOSO untuk subjek 1..9 saja ([[1],...,[9]]); subjek 10 selalu di train, tidak pernah jadi test.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .base import Recording

NAME = "recgym"
FREQ = 20
WINDOW_SECONDS = 4
FOLDS = [[s] for s in range(1, 10)]
CHANNELS = ["A_x", "A_y", "A_z", "G_x", "G_y", "G_z", "C_1"]
LABELS = ["Adductor", "ArmCurl", "BenchPress", "LegCurl", "LegPress", "Null", "Riding",
          "RopeSkipping", "Running", "Squat", "StairClimber", "Walking"]


def load(root):
    f = next(Path(root).rglob("RecGym.csv"))
    d = pd.read_csv(f, usecols=["Subject", "Position"] + CHANNELS + ["Workout"])
    d = d[d["Position"] == "wrist"].dropna()  # resmi: hanya sensor pergelangan tangan
    to_index = {n: i for i, n in enumerate(LABELS)}
    subject = d["Subject"].to_numpy()
    # Blok = deretan baris dengan subjek sama (resmi). Window bisa melintasi pergantian workout.
    block = np.cumsum(np.r_[0, subject[1:] != subject[:-1]])
    return Recording(d[CHANNELS].to_numpy(np.float32), d["Workout"].map(to_index).to_numpy(),
                     subject, block, label_names=LABELS, channel_names=CHANNELS)
