"""Tabel params & MACs: paper (Fig. 2) vs kode resmi vs kode kita.
Jalankan dari root repo: python scripts/compare_params.py
Kode resmi (reference/) hanya dipakai untuk cross-check, tidak dicopy.
"""
import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics import count_macs, count_params
from src.models.tinierhar import TinierHAR

# Model resmi dimuat langsung dari file-nya
spec = importlib.util.spec_from_file_location("official", ROOT / "reference/models/TinierHAR.py")
official = importlib.util.module_from_spec(spec)
spec.loader.exec_module(official)
OFF_CFG = dict(nb_conv_blocks=4, nb_filters=4, nb_units_gru=16, drop_prob=0.3)  # reference/configs/model.yaml

# nama: (C, kelas, fs Hz, params paper, MACs paper)  -- C & kelas dari reference/configs/data.yaml
DATA = {
    "MHEALTH": (23, 12, 50, 20.5e3, 2.4e6),
    "UCI-HAR": (9, 6, 50, 9.6e3, 637.4e3),
    "PAMAP2": (18, 12, 33, 16.7e3, 1.2e6),
    "DSADS": (45, 19, 25, 37.7e3, 2.3e6),
    "RECGYM": (7, 12, 20, 8.3e3, 319.0e3),
}


def fmt(v):
    return f"{v/1e6:.2f}M" if v >= 1e6 else f"{v/1e3:.1f}K"


print(f"{'dataset':8} {'T':>4} {'C':>3} {'K':>3} | {'params paper':>12} {'resmi':>8} {'kita':>8} | "
      f"{'MACs paper':>10} {'kita T=4s':>10} {'kita T=2.56s':>12}")
for name, (C, K, fs, p_paper, m_paper) in DATA.items():
    T = int(4 * fs)
    ours = TinierHAR(C, K)
    off = official.TinierHAR_Model((1, 1, T, C), K, 1, OFF_CFG)
    macs = count_macs(ours, T, C)
    extra = fmt(count_macs(ours, 128, C)) if name == "UCI-HAR" else "-"
    assert count_params(ours) == off.number_of_parameters(), name
    print(f"{name:8} {T:>4} {C:>3} {K:>3} | {fmt(p_paper):>12} {off.number_of_parameters():>8} "
          f"{count_params(ours):>8} | {fmt(m_paper):>10} {fmt(macs):>10} {extra:>12}")
