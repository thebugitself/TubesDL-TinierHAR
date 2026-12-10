"""MHEALTH (UCI #319). 10 subjek, 50 Hz, 23 kanal sensor, 12 aktivitas (+ kelas 0 'null' dibuang).

Fold: mengikuti kode resmi -> 5 fold berisi 2 subjek ([1,2],[3,4],...), BUKAN LOSO murni
(paper bilang leave-one-subject-out). Lihat docs/DISCREPANCIES.md.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .base import Recording

NAME = "mhealth"
FREQ = 50
WINDOW_SECONDS = 4
FOLDS = [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]]
LABELS = ["null", "Standing still", "Sitting and relaxing", "Lying down", "Walking", "Climbing stairs",
          "Waist bends forward", "Frontal elevation of arms", "Knees bending", "Cycling", "Jogging",
          "Running", "Jump front & back"]


def load(root):
    xs, ys, subs = [], [], []
    for s in range(1, 11):
        f = next(Path(root).rglob(f"mHealth_subject{s}.log"))
        d = pd.read_csv(f, sep=r"\s+", header=None)           # 24 kolom: 23 sensor + label
        d = d.interpolate(method="linear", limit_direction="both")  # sama dengan resmi
        xs.append(d.iloc[:, :23].to_numpy(np.float32))
        ys.append(d.iloc[:, 23].to_numpy(np.int64))
        subs.append(np.full(len(d), s))
    subject = np.concatenate(subs)
    # 1 blok per subjek: window kontinu, bisa melintasi pergantian aktivitas (drop_transition=False di resmi)
    return Recording(np.concatenate(xs), np.concatenate(ys), subject, block=subject.copy(),
                     label_names=LABELS, null_labels=(0,))
