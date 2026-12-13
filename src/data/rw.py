"""RW = RealWorld HAR. 15 subjek (proband1..15), 8 aktivitas, akselerometer di 7 posisi tubuh
(chest, forearm, head, shin, thigh, upperarm, waist) = 21 kanal, di-resample ke 50 Hz (20 ms).

Mengikuti kode resmi: tiap (subjek, aktivitas) = 1 blok; sinyal tiap posisi di-resample 20 ms (rata-rata
+ interpolasi linear) lalu digabung per timestamp; baris dengan NaN dibuang; fold = leave-one-subject-out
(15 fold). Struktur: <root>/proband<N>/data/acc_<aktivitas>_csv.zip (kadang berisi zip bersarang).
"""
import re
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from .base import Recording

NAME = "rw"
FREQ = 50
WINDOW_SECONDS = 4
FOLDS = [[s] for s in range(1, 16)]
ACTIVITIES = ["climbingdown", "climbingup", "jumping", "lying", "running", "sitting", "standing", "walking"]
POSITIONS = ["chest", "forearm", "head", "shin", "thigh", "upperarm", "waist"]
CHANNELS = [f"acc_{a}_{p}" for p in POSITIONS for a in "xyz"]


def _open_zip(path):
    """Jika zip berisi zip lain, pakai yang terakhir menurut urutan nama (sama dengan resmi: max namelist)."""
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if any(".zip" in n for n in names):
            return BytesIO(z.read(max(names)))
    return path


def _read_activity(path):
    """-> DataFrame (index waktu 20 ms) dengan 21 kolom acc_<xyz>_<posisi>."""
    tables = {}
    with zipfile.ZipFile(_open_zip(path)) as z:
        for name in z.namelist():
            if "csv" not in name:
                continue
            loc = name[name.rfind("_") + 1:name.rfind(".")]
            t = pd.read_csv(z.open(name)).rename(columns={
                "attr_x": f"acc_x_{loc}", "attr_y": f"acc_y_{loc}", "attr_z": f"acc_z_{loc}", "attr_time": "timestamp"})
            t = t.drop(columns="id")
            t["timestamp"] = pd.to_datetime(t["timestamp"], unit="ms")
            tables[loc] = t.set_index("timestamp").resample("20ms").mean().interpolate(method="linear")
    merged = pd.DataFrame()
    for loc in tables:
        merged = pd.merge(merged, tables[loc], left_index=True, right_index=True, how="outer")
    return merged


def load(root):
    xs, ys, subs, blocks = [], [], [], []
    b = 0
    for pdir in sorted(Path(root).rglob("proband*"), key=lambda p: int(re.findall(r"\d+", p.name)[0])):
        sub = int(re.findall(r"\d+", pdir.name)[0])
        for k, act in enumerate(ACTIVITIES):
            df = _read_activity(pdir / "data" / f"acc_{act}_csv.zip")[CHANNELS].dropna()
            xs.append(df.to_numpy(np.float32))
            ys.append(np.full(len(df), k, dtype=np.int64))
            subs.append(np.full(len(df), sub))
            blocks.append(np.full(len(df), b))
            b += 1
    return Recording(np.concatenate(xs), np.concatenate(ys), np.concatenate(subs), np.concatenate(blocks),
                     label_names=ACTIVITIES, channel_names=CHANNELS)
