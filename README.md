# Reimplementasi TinierHAR (PyTorch)

Tugas besar Deep Learning: reimplementasi paper **"TinierHAR: Towards Ultra-Lightweight Deep Learning Models for
Efficient Human Activity Recognition on Edge Devices"** (Bian et al., ISWC 2025, `docs/paper.pdf`).
Kode ditulis ulang dari nol (sederhana dan modular); kode resmi (`reference/`, tidak di-commit) hanya dipakai
untuk cross-check.

Model: Residual Depthwise-Separable CNN -> BiGRU -> Attention aggregation -> Linear
(~8K-38K parameter, tergantung dataset).

## Status

| Dataset | Kode | Data diuji | Hasil |
|---|---|---|---|
| MHEALTH | ✅ | ✅ (identik dengan dataloader resmi) | lihat `docs/RESULTS.md` |
| UCI-HAR | ✅ | ✅ (identik dengan dataloader resmi) | lihat `docs/RESULTS.md` |
| PAMAP2 | ✅ parser ditulis | ❌ belum dijalankan pada data asli | - |
| DSADS | ✅ parser ditulis | ❌ belum dijalankan (unduhan UCI lambat) | - |
| RECGYM | ✅ parser ditulis | ❌ file UCI korup, perlu unduh dari Kaggle | - |

Penjelasan lengkap perbedaan paper / kode resmi / kode kita: `docs/DISCREPANCIES.md`.

## Instalasi

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # torch, numpy, pandas, scikit-learn, pyyaml, ptflops, matplotlib, pytest
python -m pytest -q tests              # 34 test (5 di-skip bila reference/ tidak ada)
```

## Download data

```bash
python scripts/download_data.py mhealth uci          # -> data/mhealth, data/uci   (data/ ada di .gitignore)
python scripts/download_data.py pamap2 dsads         # PAMAP2 ±690 MB; DSADS dari UCI kadang sangat lambat
```

**RECGYM:** zip di UCI (#1128) korup (±60 MB pertama berisi nol), jadi `download_data.py recgym` akan gagal.
Unduh `RecGym.csv` dari Kaggle (`zhaxidelebsz/10-gym-exercises-with-615-abstracted-features`) dan taruh di
`data/recgym/RecGym.csv`.

Verifikasi data & bandingkan dengan dataloader resmi:

```bash
python scripts/verify_data.py mhealth uci            # jumlah window, kelas, distribusi label per fold
git clone https://github.com/zhaxidele/TinierHAR reference
pip install "pandas<3"                               # dataloader resmi memakai API pandas lama
python scripts/compare_official.py mhealth --work /tmp/off_mhealth
```

## Menjalankan

```bash
# smoke test: 1 fold, 1 seed, 5 epoch
python -m src.train --dataset mhealth --quick

# reproduksi penuh: 5 seed x semua fold (bisa di-resume: fold yang sudah selesai dilewati)
python -m src.train --dataset mhealth --seeds 1 2 3 4 5 --out runs

# eksperimen tambahan / ablation lewat config
python -m src.train --dataset mhealth --seeds 1 2 3 4 5 --out runs --config configs/experiments/e1_m8n32.yaml
```

Hasil per fold: `runs/<dataset>/<nama-eksperimen>/seed_<s>/fold_<i>.json` (+ checkpoint `.pt`).
Opsi lain: `--folds 0 2` (hanya fold tertentu), `--data-root`.

### Di Google Colab (GPU T4)

Tiap anggota membuka satu notebook `notebooks/run_<dataset>.ipynb`: mount Drive -> clone repo -> install ->
download data -> smoke test -> training penuh -> tabel ringkasan. Hasil disimpan di Google Drive
(`MyDrive/tinierhar_runs`) dan **otomatis di-resume** bila sesi Colab putus (jalankan ulang semua sel).
Isi `REPO_URL` di sel kedua dengan URL repo kelompok.

## Reproduksi tabel hasil

```bash
jupyter notebook notebooks/analysis.ipynb      # atur RUNS ke folder hasil (lokal: ../runs, Colab: Drive)
```

atau dari Python:

```python
from src.analysis import summary_table, compare_to_baseline
tab = summary_table("runs")            # mean ± std macro F1 vs paper, capaian %, status, params, MACs
compare_to_baseline(tab)               # ΔF1 dan rasio params/MACs eksperimen vs baseline
```

Aturan status: capaian = F1 kita / F1 paper; >=95% **tercapai**, 90-95% **mendekati**, <90% **belum**.
Cek kolom `n_seed` dan `n_fold` sebelum menarik kesimpulan (hasil parsial ditandai di sana).

## Eksperimen tambahan (Fase 4, semua lewat config)

| Config | Isi |
|---|---|
| `e1_m8n32.yaml`, `e1_m8n32_f8.yaml` | E1: model lebih besar (M=8, N=32; + filter 8) |
| `e2_augment.yaml` | E2: jitter + scaling + magnitude warp (`src/augment.py`) |
| `e3_label_smoothing.yaml`, `e3_cosine.yaml` | E3: label smoothing 0.1 / cosine LR |
| `abl_no_conv/shortcut/gru/attention.yaml` | Ablation Sec. 5.1 |

## Struktur repo

```
src/
  models/tinierhar.py   # DepthwiseSeparableConv, ResidualSepConvBlock, BiGRU, AttentionAggregation, TinierHAR
  data/base.py          # sliding window, label, normalisasi, split fold, validasi
  data/<dataset>.py     # parser mentah -> Recording (mhealth, uci, pamap2, dsads, recgym)
  train.py              # training/eval per fold & seed, early stopping, resume
  metrics.py            # macro F1, accuracy, params, MACs
  augment.py            # jitter, scaling, magnitude warp (E2)
  analysis.py           # tabel hasil vs paper
configs/                # default.yaml, <dataset>.yaml (angka paper), experiments/*.yaml
scripts/                # download_data.py, verify_data.py, compare_official.py, compare_params.py, make_notebooks.py
notebooks/              # run_<dataset>.ipynb (Colab), analysis.ipynb
tests/                  # shape, parameter, data, training
docs/                   # paper.pdf, DISCREPANCIES.md, CODE_WALKTHROUGH.md, RESULTS.md
PAPER_TO_CODE.md        # peta bagian paper -> file/fungsi
```
