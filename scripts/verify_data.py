"""Verifikasi pipeline data: jumlah window, kelas, kanal, dan distribusi label per fold.
Pakai: python scripts/verify_data.py mhealth uci ... [--root data]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import DATASETS, load_dataset  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("datasets", nargs="*", default=list(DATASETS))
ap.add_argument("--root", default="data")
args = ap.parse_args()

for name in args.datasets:
    d = load_dataset(name, args.root)
    print(f"\n=== {name}: window={d.window} C={d.n_channels} kelas={d.n_classes} total window={len(d.y)}")
    print("  kelas:", d.class_names)
    for i in range(len(d.folds)):
        info = d.describe_fold(i)
        print(f"  fold {i}: test={info['test_subjects']} train+val={info['n_train_val']} test={info['n_test']} "
              f"label_test={info['test_label_counts']}")
    f = d.get_fold(0, seed=1)
    for k, (X, y) in f.items():
        print(f"  fold0 {k}: X{X.shape} mean={X.mean():+.3f} std={X.std():.3f} kelas_unik={len(set(y.tolist()))}")
