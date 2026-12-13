"""HAPT (UCI #341, smartphone-based recognition of human activities and postural transitions).
30 subjek, 50 Hz, 6 kanal (acc + gyro mentah), 12 kelas; label 0 (tidak berlabel) dibuang.

Mengikuti kode resmi: 1 rekaman (acc/gyro_exp<E>_user<U>.txt) = 1 blok; label diisi dari labels.txt
(kolom: exp, user, activity, start, end; end inklusif); fold = 10 fold x 3 subjek.
"""
import re
from pathlib import Path

import numpy as np

from .base import Recording

NAME = "hapt"
FREQ = 50
WINDOW_SECONDS = 4
FOLDS = [list(range(i, i + 3)) for i in range(1, 31, 3)]
LABELS = ["Null_Class", "WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING",
          "STAND_TO_SIT", "SIT_TO_STAND", "SIT_TO_LIE", "LIE_TO_SIT", "STAND_TO_LIE", "LIE_TO_STAND"]
CHANNELS = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]


def load(root):
    raw = next(p.parent for p in Path(root).rglob("labels.txt"))
    labels = np.loadtxt(raw / "labels.txt")
    recs = []
    for f in raw.glob("acc_exp*_user*.txt"):
        exp, user = (int(v) for v in re.findall(r"\d+", f.name))
        recs.append((user, exp, f))
    xs, ys, subs, blocks = [], [], [], []
    for b, (user, exp, f) in enumerate(sorted(recs)):
        acc = np.loadtxt(f)
        gyro = np.loadtxt(raw / f"gyro_exp{exp:02d}_user{user:02d}.txt")
        x = np.concatenate([acc, gyro], axis=1).astype(np.float32)
        y = np.zeros(len(x), dtype=np.int64)
        for _, _, act, start, end in labels[(labels[:, 0] == exp) & (labels[:, 1] == user)]:
            y[int(start):int(end) + 1] = int(act)
        xs.append(x)
        ys.append(y)
        subs.append(np.full(len(x), user))
        blocks.append(np.full(len(x), b))
    return Recording(np.concatenate(xs), np.concatenate(ys), np.concatenate(subs), np.concatenate(blocks),
                     label_names=LABELS, null_labels=(0,), channel_names=CHANNELS)
