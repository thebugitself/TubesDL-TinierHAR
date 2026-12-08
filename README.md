# TinierHAR - Reimplementasi PyTorch

Tugas besar Deep Learning (kelompok 5 orang): reimplementasi paper
**"TinierHAR: Towards Ultra-Lightweight Deep Learning Models for Efficient Human Activity Recognition on Edge Devices"**
(Bian et al., ISWC 2025).

> Repo ini masih tahap awal (kerangka). Kode diisi bertahap oleh tiap anggota sesuai
> [`docs/PEMBAGIAN_TUGAS.md`](docs/PEMBAGIAN_TUGAS.md). README lengkap (instalasi, cara menjalankan, struktur repo)
> akan menggantikan file ini oleh Anggota 5.

## Struktur target

```
src/models/    # model TinierHAR
src/data/      # parser dataset + sliding window + fold
src/           # train.py, metrics.py, augment.py, analysis.py
configs/       # default.yaml, <dataset>.yaml, experiments/
scripts/       # download data, verifikasi, generator notebook
notebooks/     # run_<dataset>.ipynb (Colab), analysis.ipynb
tests/         # test shape, parameter, data, training
docs/          # pembagian tugas, DISCREPANCIES, CODE_WALKTHROUGH
```

## Kontribusi

Satu branch per anggota (`feat/<nama>-<bagian>`), commit kecil, Pull Request ke `main`, minimal 1 review.
Dataset, checkpoint, dan hasil training **tidak** di-commit (lihat `.gitignore`).
