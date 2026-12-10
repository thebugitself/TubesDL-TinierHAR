"""Cross-check pipeline kita vs dataloader resmi (reference/): jumlah window & distribusi label per fold.
Hanya untuk verifikasi (kode resmi dijalankan apa adanya, tidak dicopy). Lambat (pandas) -> jalankan per dataset.
Pakai: python scripts/compare_official.py mhealth [--root data] [--work /tmp/xxx]
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_dataset  # noqa: E402

# nama folder yang diharapkan configs/data.yaml resmi -> folder data kita
OFFICIAL_DIR = {"mhealth": ("MHEALTH_Dataset", "mhealth"), "uci": ("UCIHAR_Dataset", "uci"),
                "pamap2": ("PAMAP2_Dataset/Protocol", "pamap2"), "dsads": ("DSADS_Dataset", "dsads"),
                "recgym": ("RecGym_Dataset", "recgym")}

ap = argparse.ArgumentParser()
ap.add_argument("dataset")
ap.add_argument("--root", default="data")
ap.add_argument("--work", required=True, help="folder kerja (cache window resmi ditulis di sini)")
a = ap.parse_args()
name = a.dataset

# --- siapkan symlink supaya path resmi (datasets/<filename>) menunjuk ke data kita
work = Path(a.work).resolve()
(work / "datasets").mkdir(parents=True, exist_ok=True)
target = (ROOT / a.root / name).resolve()
rel, _ = OFFICIAL_DIR[name]
link = work / "datasets" / rel
link.parent.mkdir(parents=True, exist_ok=True)
sub = {"mhealth": "MHEALTHDATASET", "uci": "UCI HAR Dataset", "pamap2": "PAMAP2_Dataset/Protocol",
       "dsads": "data", "recgym": "."}[name]
if not link.exists():
    link.symlink_to((target / sub).resolve())

# --- kode resmi
sys.path.insert(0, str(ROOT / "reference"))
os.chdir(work)
import yaml  # noqa: E402
from dataloaders import data_dict  # noqa: E402

cfg = yaml.safe_load(open(ROOT / "reference/configs/data.yaml"))[name]


class D(dict):
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__


args = D(root_path=str(work / "datasets" / rel),
         freq_save_path="Freq_data", window_save_path="Sliding_window", drop_transition=False,
         datanorm_type="standardization", train_vali_quote=0.9, difference=False, filtering=False,
         magnitude=False, load_all=False, wavelet_function=None, representation_type="time",
         exp_mode="LOCV", pos_select=None, sensor_select=None, data_name=name,
         sampling_freq=cfg["sampling_freq"], windowsize=int(cfg["window_seconds"] * cfg["sampling_freq"]))
off = data_dict[name](args)

ours = load_dataset(name, str(ROOT / a.root))
print(f"\n{name}: window resmi={args.windowsize} kita={ours.window}")
ok = True
for i in range(off.num_of_cv):
    off.update_train_val_test_keys()
    classes = off.no_drop_activites
    to_new = {c: k for k, c in enumerate(classes)}
    labels = [to_new[off.data_y.iloc[off.test_slidingwindows[j][1]:off.test_slidingwindows[j][2]].mode().loc[0]]
              for j in off.test_window_index]
    cnt = np.bincount(labels, minlength=len(classes))
    n_tv = len(off.train_window_index) + len(off.vali_window_index)
    mine = ours.describe_fold(i)
    same = (mine["n_test"] == len(labels) and mine["n_train_val"] == n_tv and mine["test_label_counts"] == cnt.tolist())
    ok &= same
    print(f"fold {i} test={off.test_keys}: resmi train+val={n_tv} test={len(labels)} | kita train+val={mine['n_train_val']} "
          f"test={mine['n_test']} | label sama={mine['test_label_counts'] == cnt.tolist()} -> {'OK' if same else 'BEDA'}")
print("SEMUA COCOK" if ok else "ADA PERBEDAAN")
